"""Chemistry-domain extraction tools (lazy-loaded only when declared in schema)."""

from __future__ import annotations

import ast
import json
import os  # noqa: F401 (re-exported for test monkeypatching)
import re
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field, field_validator

from ae.core.schema.domain_tools import opsin_runner
from ae.core.schema.tools import RegisteredToolProvider

_MARKUSH_DUMMY_RE = re.compile(r"\[\*:\d+\]|\[\d+\*\]")
_MARKUSH_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]+)`")
_MARKUSH_VISUAL_BLOCK_RE = re.compile(
    r"<visual\s+id=[\"'](?P<id>[^\"']+)[\"'][^>]*>(?P<body>.*?)</visual>",
    re.S | re.IGNORECASE,
)
_MARKUSH_CONTEXT_RE = re.compile(
    r"(?:Attachment\s+Points|substituent|Markush|\bR\s*[1-9]\b|\bR_[1-9]\b)",
    re.IGNORECASE,
)
_KEY_INT_RE = re.compile(r"(\d+)")
_HYDROGEN_TOKENS = frozenset({"h", "[h]", "*-h", "h-*"})

_MARKUSH_POLICY_HINT = (
    "TOOL `assemble_markush_smiles`:\n"
    "- The document contains unexpanded Markush scaffolds or R-group fragments with attachment "
    "points (`[*:1]`, `[*:2]`, ...).\n"
    "- NEVER mentally concatenate or manually rewrite SMILES strings with `[*:n]` placeholders.\n"
    "- Gather the complete core `scaffold_smiles` and each compound's substituent SMILES map (e.g. "
    "`{\"1\": \"[*:1]C\"}`, `{\"1\": \"[*:1]c1ccc(Cl)cc1\"}`), and call `assemble_markush_smiles` "
    "once per series in batch.\n"
    "- PREFIX `[*:n]` RULE FOR CYCLES: Always place `[*:n]` as a prefix at the start of the "
    "substituent fragment (e.g. `[*:1]c1ccc(F)cc1`). In any cyclic SMILES notation `...1`, the "
    "ring-closing digit denotes the *last* atom of the ring, so appending `[*:1]` as a suffix "
    "(`c1...c1[*:1]`) shifts the attachment point from C-1 to the last ring atom and silently "
    "changes the positional isomer.\n"
    "- VERIFY `attached_substituents` ECHO: After calling `assemble_markush_smiles`, verify each "
    "entry's `attached_substituents` (canonicalized rooted at `[*:n]` = position 1) against the "
    "substituent descriptions in the document; if any positional isomer or attachment site "
    "mismatches, immediately re-call `assemble_markush_smiles` with the corrected fragment.\n"
    "- VARIABLE RING & INTRARING POSITIONS: If `Attachment Points` marks a site as `(variable ring "
    "position)` (`ring_variable`), the `[*:n]` position in `<visual>` `scaffold_smiles` is "
    "provisional — do NOT blindly attach substituents with explicit ring locants (e.g. `2-Me`, "
    "`4-Cl`) to it; prefer `resolve_iupac_to_smiles` when prose gives an explicit IUPAC name, or "
    "move `[*:n]` to the true ring locant in `scaffold_smiles` before calling "
    "`assemble_markush_smiles`. For intraring variable atoms (`degree >= 2`, e.g. `X = CH / N`), "
    "which cannot be assembled by terminal dummy substitution,"
    " substitute the actual ring atom into `scaffold_smiles` for each sub-series and assemble only "
    "terminal (`degree == 1`) substituents via `assemble_markush_smiles`.\n"
    "- CROSS-CHECK VLM BLOCKS AGAINST PROSE/IUPAC: Always cross-check substituent positions, "
    "positional isomers, and scaffolds parsed in `<visual>` tables/schemes against explicit IUPAC "
    "names and compound descriptions in the document text/experimental section. If a `<visual>` "
    "block contradicts unambiguous chemical nomenclature in the prose, the text nomenclature takes "
    "precedence.\n"
    "- NO DUMMY CALLS: Never invoke `assemble_markush_smiles` with placeholder/test `compound_id` "
    "values (such as `\"test\"`); only call it with real `compound_id`s from the document."
)


def _parse_attachment_map_num(raw_key: Any) -> Optional[int]:
    """Extract numeric attachment index from keys like '1', '[*:1]', '1*', or 'R1'."""
    if isinstance(raw_key, int):
        return raw_key
    m = _KEY_INT_RE.search(str(raw_key or "").strip())
    return int(m.group(1)) if m else None


def _is_hydrogen_substituent(sub_smi: str, map_num: int) -> bool:
    """Return True if substituent represents explicit hydrogen capping."""
    cleaned = sub_smi.strip().lower().replace(" ", "")
    if cleaned in _HYDROGEN_TOKENS:
        return True
    if cleaned in (
        f"[h][*:{map_num}]",
        f"[*:{map_num}][h]",
        f"[h][{map_num}*]",
        f"[{map_num}*][h]",
        f"[*:{map_num}]h",
        f"h[*:{map_num}]",
        f"[{map_num}*]h",
        f"h[{map_num}*]",
    ):
        return True
    return False


def _find_dummy_atoms(
    mol: Any,
    map_num: int,
    *,
    allow_single_unmapped_fallback: bool = True,
) -> List[Any]:
    """Locate dummy atoms matching atom-map or isotope number, with optional unmapped fallback."""
    matched: List[Any] = []
    all_dummies: List[Any] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            all_dummies.append(atom)
            if atom.GetAtomMapNum() == map_num or atom.GetIsotope() == map_num:
                matched.append(atom)
    if matched:
        return matched
    if (
        allow_single_unmapped_fallback
        and len(all_dummies) == 1
        and all_dummies[0].GetAtomMapNum() == 0
        and all_dummies[0].GetIsotope() == 0
    ):
        return all_dummies
    return []


def _format_rooted_substituent(sub_str: str, map_num: int) -> Optional[str]:
    """Return canonical SMILES of ``sub_str`` rooted at its ``[*:map_num]`` dummy, or ``'H'``."""
    if not isinstance(sub_str, str) or not sub_str.strip():
        return None
    cleaned = sub_str.strip()
    if _is_hydrogen_substituent(cleaned, map_num):
        return "H"
    try:
        from rdkit import Chem, rdBase
    except ImportError:
        return None

    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")

    sub_mol = Chem.MolFromSmiles(cleaned)
    if sub_mol is None:
        return None
    sub_dummies = _find_dummy_atoms(
        sub_mol, map_num, allow_single_unmapped_fallback=True
    )
    if len(sub_dummies) != 1:
        return None

    dummy_idx = sub_dummies[0].GetIdx()
    sub_copy = Chem.Mol(sub_mol)
    dummy_atom = sub_copy.GetAtomWithIdx(dummy_idx)
    if dummy_atom.GetAtomMapNum() == 0:
        dummy_atom.SetAtomMapNum(map_num)
        dummy_atom.SetIsotope(0)
    return Chem.MolToSmiles(
        sub_copy,
        canonical=True,
        isomericSmiles=True,
        rootedAtAtom=dummy_idx,
    )


def _molzip_attach(
    Chem: Any,
    rw: Any,
    scaf_dummy_idx: int,
    sub_mol: Any,
    sub_dummy_idx: int,
) -> Any:
    """Attach ``sub_mol`` onto ``rw`` at ``scaf_dummy_idx`` via ``Chem.molzip``."""
    saved_labels: list[tuple[int, int, int]] = []
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() == 0:
            a_idx = atom.GetIdx()
            saved_labels.append((a_idx, atom.GetAtomMapNum(), atom.GetIsotope()))
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)
    rw.GetAtomWithIdx(scaf_dummy_idx).SetAtomMapNum(9999)

    sub_copy = Chem.RWMol(sub_mol)
    for atom in sub_copy.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomMapNum(0)
            atom.SetIsotope(0)
    sub_copy.GetAtomWithIdx(sub_dummy_idx).SetAtomMapNum(9999)

    zipped = Chem.molzip(rw.GetMol(), sub_copy.GetMol())
    rw_zipped = Chem.RWMol(zipped)
    for orig_idx, amap, iso in saved_labels:
        if orig_idx == scaf_dummy_idx:
            continue
        new_idx = orig_idx - 1 if orig_idx > scaf_dummy_idx else orig_idx
        if 0 <= new_idx < rw_zipped.GetNumAtoms():
            a = rw_zipped.GetAtomWithIdx(new_idx)
            if a.GetAtomicNum() == 0:
                a.SetAtomMapNum(amap)
                a.SetIsotope(iso)
    return rw_zipped


def assemble_markush_single(
    scaffold_smiles: str,
    substituents: Dict[str, str],
) -> Tuple[Optional[str], Optional[str]]:
    """Deterministically substitute R-group SMILES fragments into a Markush scaffold via RDKit.

    Args:
        scaffold_smiles: Core scaffold SMILES containing attachment points such as ``[*:1]``.
        substituents: Mapping from attachment index (e.g. ``"1"`` or ``"[*:1]"``) to substituent
            fragment SMILES (e.g. ``"C[*:1]"`` or ``"H"``).

    Returns:
        Tuple of ``(canonical_smiles, error_message)``.
    """
    if not scaffold_smiles or not isinstance(scaffold_smiles, str) or not scaffold_smiles.strip():
        return None, "scaffold_smiles must be a non-empty string"

    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        return None, (
            f"RDKit is required for Markush assembly: {exc}"
        )

    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")

    scaf_mol = Chem.MolFromSmiles(scaffold_smiles.strip())
    if scaf_mol is None:
        return None, f"Invalid scaffold_smiles: {scaffold_smiles!r}"

    rw = Chem.RWMol(scaf_mol)
    allow_scaf_unmapped = len(substituents or {}) == 1
    used_hydrogen_capping = False

    try:
        for raw_key, raw_sub in (substituents or {}).items():
            map_num = _parse_attachment_map_num(raw_key)
            if map_num is None:
                return None, f"Could not parse attachment index from key {raw_key!r}"
            if not isinstance(raw_sub, str) or not raw_sub.strip():
                return None, f"Empty substituent SMILES for attachment point {map_num}"

            sub_str = raw_sub.strip()
            matched_any = False

            while True:
                scaf_dummies = _find_dummy_atoms(
                    rw, map_num, allow_single_unmapped_fallback=allow_scaf_unmapped
                )
                if not scaf_dummies:
                    break
                matched_any = True
                scaf_dummy = scaf_dummies[0]
                neighbors = list(scaf_dummy.GetNeighbors())
                if len(neighbors) != 1:
                    return None, (
                        f"Attachment point [*:{map_num}] in scaffold must have degree 1 "
                        f"(got {len(neighbors)})"
                    )
                scaf_nbr = neighbors[0]
                scaf_bond = rw.GetBondBetweenAtoms(
                    scaf_dummy.GetIdx(), scaf_nbr.GetIdx()
                ).GetBondType()

                if _is_hydrogen_substituent(sub_str, map_num):
                    if scaf_bond != Chem.BondType.SINGLE:
                        return None, (
                            f"Cannot cap non-single bond ({scaf_bond}) at [*:{map_num}] "
                            f"with hydrogen"
                        )
                    used_hydrogen_capping = True
                    if hasattr(Chem, "molzip"):
                        h_mol = Chem.MolFromSmiles("[H][*:9999]")
                        h_dummy_idx = next(
                            a.GetIdx() for a in h_mol.GetAtoms() if a.GetAtomicNum() == 0
                        )
                        rw = _molzip_attach(Chem, rw, scaf_dummy.GetIdx(), h_mol, h_dummy_idx)
                    else:
                        rw.RemoveAtom(scaf_dummy.GetIdx())
                    continue

                sub_mol = Chem.MolFromSmiles(sub_str)
                if sub_mol is None:
                    return None, f"Invalid substituent SMILES {sub_str!r} for [*:{map_num}]"

                sub_dummies = _find_dummy_atoms(
                    sub_mol, map_num, allow_single_unmapped_fallback=True
                )
                if len(sub_dummies) != 1:
                    return None, (
                        f"Substituent SMILES {sub_str!r} must contain exactly 1 attachment "
                        f"dummy atom for [*:{map_num}] (found {len(sub_dummies)})"
                    )
                sub_dummy = sub_dummies[0]
                sub_nbrs = list(sub_dummy.GetNeighbors())
                if len(sub_nbrs) != 1:
                    return None, (
                        f"Substituent attachment dummy in {sub_str!r} must have degree 1"
                    )
                sub_nbr_idx = sub_nbrs[0].GetIdx()
                sub_bond = sub_mol.GetBondBetweenAtoms(
                    sub_dummy.GetIdx(), sub_nbr_idx
                ).GetBondType()
                bond_type = sub_bond if sub_bond != Chem.BondType.SINGLE else scaf_bond

                if bond_type == Chem.BondType.SINGLE and hasattr(Chem, "molzip"):
                    # Preserve tetrahedral chirality natively via RDKit molzip
                    rw = _molzip_attach(Chem, rw, scaf_dummy.GetIdx(), sub_mol, sub_dummy.GetIdx())
                else:
                    offset = rw.GetNumAtoms()
                    combo = Chem.RWMol(Chem.CombineMols(rw.GetMol(), sub_mol))
                    combo.AddBond(scaf_nbr.GetIdx(), offset + sub_nbr_idx, bond_type)
                    for rm_idx in sorted(
                        (scaf_dummy.GetIdx(), offset + sub_dummy.GetIdx()), reverse=True
                    ):
                        combo.RemoveAtom(rm_idx)
                    rw = combo

            if not matched_any:
                return None, (
                    f"Attachment point [*:{map_num}] (key {raw_key!r}) not found in "
                    f"scaffold {scaffold_smiles!r}"
                )

        mol = rw.GetMol()
        unresolved = [
            f"[*:{a.GetAtomMapNum() or a.GetIsotope() or '?'}]"
            for a in mol.GetAtoms()
            if a.GetAtomicNum() == 0
        ]
        if unresolved:
            return (
                None,
                f"Unresolved Markush attachment point(s) remaining: {sorted(set(unresolved))}",
            )

        Chem.SanitizeMol(mol)
        if used_hydrogen_capping:
            mol = Chem.RemoveHs(mol)
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        return Chem.MolToSmiles(mol, isomericSmiles=True), None
    except Exception as exc:
        return None, f"Markush assembly failed: {exc}"


def _compute_formula_and_heteroatoms(smiles: str) -> Tuple[Optional[str], Dict[str, int]]:
    """Compute molecular formula and sorted non-C/H heteroatom counts via RDKit."""
    try:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
    except ImportError:
        return None, {}

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, {}

    formula = rdMolDescriptors.CalcMolFormula(mol)
    counts: Dict[str, int] = {}
    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        if sym not in ("C", "H"):
            counts[sym] = counts.get(sym, 0) + 1
    return formula, dict(sorted(counts.items()))


def assemble_markush_batch(
    scaffold_smiles: str,
    items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Assemble a batch of Markush series items from a shared scaffold and R-group maps."""
    assembled: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for item in items or []:
        cid = str(item.get("compound_id", "")).strip()
        subs = item.get("substituents") or {}
        if not isinstance(subs, dict):
            errors.append({"compound_id": cid or "?", "error": "substituents must be a dict"})
            continue
        smi, err = assemble_markush_single(scaffold_smiles, subs)
        if smi is not None:
            attached_substituents: Dict[str, str] = {}
            for raw_key, raw_sub in subs.items():
                map_num = _parse_attachment_map_num(raw_key)
                if map_num is None or not isinstance(raw_sub, str):
                    continue
                rooted = _format_rooted_substituent(raw_sub, map_num)
                if rooted is not None:
                    attached_substituents[str(map_num)] = rooted
            formula, heteroatom_counts = _compute_formula_and_heteroatoms(smi)
            assembled.append(
                {
                    "compound_id": cid,
                    "smiles": smi,
                    "attached_substituents": attached_substituents,
                    "molecular_formula": formula,
                    "heteroatom_counts": heteroatom_counts,
                }
            )
        else:
            errors.append({"compound_id": cid or "?", "error": err or "assembly error"})

    return {
        "scaffold_smiles": scaffold_smiles,
        "assembled": assembled,
        "errors": errors,
    }


def _visual_id_referenced_in_prose(visual_id: str, prose_text: str) -> bool:
    """Return True if a visual ID (e.g. 'Fig_7', 'Scheme_1') is referenced in prose."""
    if not visual_id or not prose_text:
        return False
    escaped = re.escape(visual_id.strip())
    flexible = (
        escaped.replace(r"\_", r"[\s._-]*")
        .replace("_", r"[\s._-]*")
        .replace(r"\.", r"[\s._-]*")
        .replace(r"\-", r"[\s._-]*")
    )
    return bool(re.search(rf"\b{flexible}\b", prose_text, re.IGNORECASE))


def _visual_backtick_markush_candidates(doc_text: str) -> Optional[List[str]]:
    """Return backticked visual SMILES when every dummy lies inside such spans.

    Returns ``None`` when at least one Markush dummy in ``doc_text`` lies outside
    a backticked span of a ``<visual>`` block (or when there are no dummies).
    """
    dummy_matches = list(_MARKUSH_DUMMY_RE.finditer(doc_text))
    if not dummy_matches:
        return None
    spans: List[Tuple[int, int]] = []
    candidates: List[str] = []
    for visual in _MARKUSH_VISUAL_BLOCK_RE.finditer(doc_text):
        body = visual.group("body") or ""
        body_offset = visual.start("body")
        for code in _MARKUSH_BACKTICK_SPAN_RE.finditer(body):
            spans.append(
                (body_offset + code.start(), body_offset + code.end())
            )
            candidate = code.group(1).strip()
            if candidate:
                candidates.append(candidate)
    if not spans:
        return None
    if not all(
        any(start <= dummy.start() and dummy.end() <= end for start, end in spans)
        for dummy in dummy_matches
    ):
        return None
    return candidates


def _markush_dummies_are_substitutable(candidates: List[str]) -> bool:
    """Return False only if all parsed ``[*:n]`` dummies are coordination centers.

    Uses RDKit degrees with coordination-complex parsing.  Any parse failure
    falls back to ``True`` so a genuine Markush scaffold is never lost.
    """
    try:
        from ae.core.schema.domain_validators import chemistry as dv_chem
    except Exception:
        return True

    degrees: List[int] = []
    for candidate in candidates:
        if not _MARKUSH_DUMMY_RE.search(candidate):
            continue
        try:
            mol, _err = dv_chem._parse_smiles_mol(
                candidate,
                allow_dummy_atoms=True,
                allow_fragments=True,
                allow_coordination_complexes=True,
            )
        except Exception:
            return True
        if mol is None:
            return True
        mol_degrees = [
            atom.GetDegree()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 0
        ]
        if not mol_degrees:
            return True
        degrees.extend(mol_degrees)
    if not degrees:
        return True
    return any(degree <= 2 for degree in degrees)


def is_markush_applicable(doc_text: str) -> bool:
    """Return True if ``doc_text`` contains an active Markush scaffold/series.

    Suppresses false triggers when a single incidental ``[*:n]`` dummy appears
    solely inside an unreferenced ``<visual>`` block without R-group/Markush context.
    When all dummies live in backticked visual blocks/tables, their RDKit
    degrees decide: degree <= 2 dummies are Markush attachment points, whereas
    degree >= 3 dummies are generic metal coordination centers.
    """
    if not doc_text:
        return False
    all_matches = list(_MARKUSH_DUMMY_RE.finditer(doc_text))
    if not all_matches:
        return False

    visual_candidates = _visual_backtick_markush_candidates(doc_text)
    if visual_candidates is not None:
        return _markush_dummies_are_substitutable(visual_candidates)

    prose_outside_visuals = _MARKUSH_VISUAL_BLOCK_RE.sub(" ", doc_text)
    if _MARKUSH_DUMMY_RE.search(prose_outside_visuals):
        return True

    # Dummies appear only inside <visual> blocks: check for genuine Markush series signals
    if len(all_matches) >= 2:
        return True

    for match in _MARKUSH_VISUAL_BLOCK_RE.finditer(doc_text):
        body = match.group("body") or ""
        if not _MARKUSH_DUMMY_RE.search(body):
            continue
        vis_id = (match.group("id") or "").strip()
        if _MARKUSH_CONTEXT_RE.search(body) or _visual_id_referenced_in_prose(
            vis_id, prose_outside_visuals
        ):
            return True

    return False


def _parse_json_like_arg(val: Any) -> Any:
    """Coerce JSON-stringified tool arguments emitted by some LLM function-calling backends."""
    if not isinstance(val, str):
        return val
    cleaned = val.strip()
    if not cleaned:
        return val
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(cleaned)
        except Exception:
            return val


class MarkushItemInput(BaseModel):
    """Single compound R-group assignment for batch Markush assembly."""

    compound_id: str = Field(
        description="Compound identifier matching the target compound row (e.g. '5a')"
    )
    substituents: Dict[str, str] = Field(
        description=(
            "Mapping from attachment point index (e.g. '1' or '[*:1]') to substituent SMILES "
            "fragment with [*:n] placed as a prefix at the start of the fragment "
            "(e.g. {'1': '[*:1]C'}, {'1': '[*:1]c1ccc(Cl)cc1'}, or {'1': 'H'})"
        )
    )

    @field_validator("substituents", mode="before")
    @classmethod
    def _coerce_substituents_dict(cls, v: Any) -> Any:
        parsed = _parse_json_like_arg(v)
        if isinstance(parsed, dict):
            return {str(k): str(val) for k, val in parsed.items()}
        return parsed


class AssembleMarkushBatchInput(BaseModel):
    """Arguments schema for assemble_markush_smiles tool."""

    scaffold_smiles: str = Field(
        description="Core scaffold SMILES with RDKit dummy attachment atoms (e.g. '[*:1]', '[*:2]')"
    )
    items: List[MarkushItemInput] = Field(
        description="List of compound IDs and their substituent fragment maps to assemble in batch"
    )

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_items_list(cls, v: Any) -> Any:
        return _parse_json_like_arg(v)


def build_markush_assembly_tool(**_: Any) -> Any:
    """Build the LangChain StructuredTool for deterministic RDKit Markush assembly."""
    from langchain_core.tools import StructuredTool

    def _run_assemble(
        scaffold_smiles: str,
        items: List[Any],
    ) -> str:
        norm_items: List[Dict[str, Any]] = []
        for it in items:
            if isinstance(it, BaseModel):
                norm_items.append(it.model_dump())
            elif isinstance(it, dict):
                norm_items.append(it)
        res = assemble_markush_batch(scaffold_smiles=scaffold_smiles, items=norm_items)
        return json.dumps(res, ensure_ascii=False, indent=2)

    return StructuredTool.from_function(
        func=_run_assemble,
        name="assemble_markush_smiles",
        description=(
            "Deterministically substitute R-group SMILES fragments into a Markush core scaffold "
            "with `[*:1]`, `[*:2]` attachment points via RDKit and return canonical valid SMILES "
            "for a batch of compounds."
        ),
        args_schema=AssembleMarkushBatchInput,
    )


_CHEMISTRY_STRUCTURED_HINT = (
    "CHEMICAL STRUCTURE CROSS-CHECK (VLM vs PROSE/IUPAC):\n"
    "- Always cross-check substituent positions, positional isomers (e.g. 2-chloro-6-fluorophenyl "
    "vs "
    "5-chloro-2-fluorophenyl, 6-methylpyridin-3-yl vs 2-methylpyridin-4-yl), and scaffolds parsed "
    "in "
    "`<visual>` tables/registries against explicit IUPAC names and compound descriptions in the "
    "document "
    "text/experimental section and any computed tool results (if present).\n"
    "- For Markush tool results in `--- COMPUTED TOOL RESULTS (AUTHORITATIVE) ---`, verify each "
    "item's "
    "`attached_substituents` echo (canonicalized rooted at `[*:n]` = position 1) against the "
    "document's "
    "substituent descriptions.\n"
    "- If a `<visual>` SMILES contradicts unambiguous chemical nomenclature in the prose or "
    "authoritative "
    "computed SMILES in `--- COMPUTED TOOL RESULTS (AUTHORITATIVE) ---` (when provided), the prose "
    "IUPAC "
    "nomenclature / computed SMILES takes precedence."
)


def get_markush_assembly_tool_provider() -> RegisteredToolProvider:
    """Return the RegisteredToolProvider descriptor for Markush SMILES assembly."""
    return RegisteredToolProvider(
        name="assemble_markush_smiles",
        build_tool=build_markush_assembly_tool,
        is_applicable=is_markush_applicable,
        policy_hint=_MARKUSH_POLICY_HINT,
        structured_output_hint=_CHEMISTRY_STRUCTURED_HINT,
    )


_IUPAC_POLICY_HINT = (
    "TOOL `resolve_iupac_to_smiles`:\n"
    "- Use this tool when a compound is described by an explicit IUPAC chemical name in prose or "
    "the "
    "experimental section without a ready SMILES, OR when prose specifies explicit substituent "
    "locants "
    "(e.g., `2-chloro-6-fluorophenyl`, `3-chloro-2-fluorophenyl`, `6-methylpyridin-3-yl`) so you "
    "can "
    "verify/override `<visual>` OCSR SMILES against positional isomer errors.\n"
    "- Batch all needed IUPAC names into a single `resolve_iupac_to_smiles` call (prefer `items` "
    "with "
    "`compound_id` and `iupac_name` when compound IDs are known, or `iupac_names`).\n"
    "- Calling `resolve_iupac_to_smiles` does NOT replace `assemble_markush_smiles`: if the "
    "document "
    "also contains target R-group series with `[*:n]` Markush scaffolds, still call "
    "`assemble_markush_smiles`."
)


class IupacNameItemInput(BaseModel):
    """Single compound IUPAC name entry with optional compound_id mapping."""

    compound_id: Optional[str] = Field(
        default=None,
        description="Optional compound identifier matching the target compound row (e.g. '5a')",
    )
    iupac_name: str = Field(
        description="Systematic IUPAC chemical name to convert into canonical SMILES"
    )


class ResolveIupacBatchInput(BaseModel):
    """Arguments schema for resolve_iupac_to_smiles tool."""

    iupac_names: Optional[List[str]] = Field(
        default=None,
        description=(
            "List of IUPAC chemical names to convert into canonical SMILES strings via OPSIN"
        ),
    )
    items: Optional[List[IupacNameItemInput]] = Field(
        default=None,
        description=(
            "Optional list of {compound_id, iupac_name} entries so resolved SMILES preserve "
            "compound_id mapping"
        ),
    )

    @field_validator("iupac_names", mode="before")
    @classmethod
    def _coerce_names_list(cls, v: Any) -> Any:
        if v is None:
            return None
        parsed = _parse_json_like_arg(v)
        if isinstance(parsed, str):
            return [parsed]
        return parsed

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_items_list(cls, v: Any) -> Any:
        if v is None:
            return None
        parsed = _parse_json_like_arg(v)
        if isinstance(parsed, dict):
            return [parsed]
        return parsed


_OPSIN_LOCK = threading.Lock()
_OPSIN_SEMAPHORE = threading.Semaphore(2)
_OPSIN_TIMEOUT_S = opsin_runner.DEFAULT_OPSIN_TIMEOUT_S
_IUPAC_CACHE: OrderedDict[str, str] = OrderedDict()
_IUPAC_CACHE_MAX_SIZE = 4096
_IUPAC_NEGATIVE_CACHE: OrderedDict[str, str] = OrderedDict()
_IUPAC_NEGATIVE_CACHE_MAX_SIZE = 2048
_IUPAC_DASH_TRANS = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2015": "-",
        "\u2212": "-",
    }
)
_IUPAC_WS_RE = re.compile(r"\s+")


def _normalize_iupac_cache_key(name: str) -> str:
    """Normalize Unicode dashes and whitespace in IUPAC cache keys."""
    return _IUPAC_WS_RE.sub(" ", name.translate(_IUPAC_DASH_TRANS)).strip()


_COMMON_LAB_SOLVENTS_RE = re.compile(
    r"(?<![A-Za-z0-9-])(?:"
    r"N\s*,\s*N\s*[-−–—]\s*dimethylformamide|"
    r"N\s*,\s*N\s*[-−–—]\s*dimethylacetamide|"
    r"1\s*,\s*2\s*[-−–—]\s*dichloroethane|"
    r"1\s*,\s*4\s*[-−–—]\s*dioxane|"
    r"2\s*[-−–—]\s*mercaptoethanol|"
    r"2\s*[-−–—]\s*propanol|"
    r"tert\s*[-−–—]\s*butanol|"
    r"4\s*[-−–—]\s*(?:N\s*,\s*N\s*[-−–—]\s*)?dimethylaminopyridine|"
    r"N\s*[-−–—]\s*methylmorpholine|"
    r"N\s*[-−–—]\s*methyl\s*[-−–—]\s*2\s*[-−–—]\s*pyrrolidone|"
    r"N\s*,\s*N\s*[-−–—]\s*diisopropylethylamine|"
    r"triethylamine|"
    r"trifluoroacetic\s+acid|"
    r"dimethyl\s+sulfoxide|"
    r"tetrahydrofuran|"
    r"dichloromethane|"
    r"acetonitrile|"
    r"ethyl\s+acetate|"
    r"DMAP|"
    r"NMM|"
    r"DIPEA|"
    r"TEA|"
    r"TFA"
    r")(?![A-Za-z0-9-])",
    re.IGNORECASE,
)

_IUPAC_LOCANT_PREFIX_RE = re.compile(
    r"(?:^|[\s(\[;,])(?:\d+(?:,\d+)*|[NOS](?:,[NOS])*)-"
    r"(?:chloro|fluoro|bromo|iodo|methyl|ethyl|propyl|butyl|pentyl|hexyl|phenyl|benzyl|"
    r"naphthyl|methoxy|ethoxy|hydroxy|amino|amido|nitro|cyano|carboxy|acetyl|formyl|oxo|"
    r"thio|mercapto|trifluoromethyl|trifluoromethoxy|pyridin|pyrimidin|pyrazin|pyridazin|"
    r"piperidin|piperazin|morpholin|pyrrolidin|thiophen|furan|pyrrol|imidazol|benzimidazol|"
    r"thiazol|oxazol|triazol|indol|quinolin|isoquinolin|purin|bis|tris|di|tri|tetra|penta)",
    re.IGNORECASE,
)
_IUPAC_LOCANT_SUFFIX_RE = re.compile(
    r"\b[a-z]{3,}-\d+-(?:yl|ylidene|ol|one|al|oic|ate|amide|amine|imine|ene|yne|thiol)\b",
    re.IGNORECASE,
)
_IUPAC_RING_FUSION_RE = re.compile(
    r"(?:\b\d+H-(?:benz|imid|pyr|ind|thi|fur|ox|triaz|quin)[a-z]+|"
    r"\b[a-z]+\[\d*,\d*-?[a-z]+\][a-z]+|\b\d+-\(\d+-)",
    re.IGNORECASE,
)


def is_iupac_applicable(doc_text: str) -> bool:
    """Return True if ``doc_text`` contains IUPAC-style locants or systematic chemical suffixes."""
    if not doc_text or not doc_text.strip():
        return False
    scrubbed = _COMMON_LAB_SOLVENTS_RE.sub(" ", doc_text)
    return bool(
        _IUPAC_LOCANT_PREFIX_RE.search(scrubbed)
        or _IUPAC_LOCANT_SUFFIX_RE.search(scrubbed)
        or _IUPAC_RING_FUSION_RE.search(scrubbed)
    )


def _ensure_java_in_path() -> Optional[str]:
    """Ensure a Java runtime is discoverable in PATH before importing/calling py2opsin."""
    return opsin_runner.ensure_java_in_path(which_fn=shutil.which, home_fn=Path.home)


def _invoke_py2opsin_with_timeout(
    py2opsin_fn: Any,
    uncached_names: List[str],
    tmp_fpath: str,
    timeout_s: float,
    *,
    semaphore: Optional[threading.Semaphore] = None,
) -> Any:
    """Run py2opsin in a daemon thread with timeout so a hung JVM never deadlocks callers."""
    return opsin_runner.invoke_py2opsin_with_timeout(
        py2opsin_fn,
        uncached_names,
        tmp_fpath=tmp_fpath,
        timeout_s=timeout_s,
        semaphore=semaphore,
    )


def _canonicalize_opsin_smiles(smi: str) -> Tuple[Optional[str], Optional[str]]:
    """Validate and canonicalize an OPSIN SMILES string with RDKit when available."""
    try:
        from rdkit import Chem, rdBase

        rdBase.DisableLog("rdApp.error")
        rdBase.DisableLog("rdApp.warning")
    except ImportError:
        return smi, None

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None, f"Invalid SMILES from OPSIN: {smi!r}"
    return str(Chem.MolToSmiles(mol, isomericSmiles=True)), None


def resolve_iupac_batch(
    iupac_names: Optional[List[str]] = None,
    items: Optional[List[Any]] = None,
    *,
    timeout_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Convert a batch of IUPAC chemical names (optionally keyed by compound_id) via py2opsin."""
    entries: List[Tuple[Optional[str], str]] = []
    empty_item_errors: List[Dict[str, str]] = []
    for item in items or []:
        if isinstance(item, BaseModel):
            item_dict = item.model_dump()
        elif isinstance(item, dict):
            item_dict = item
        else:
            continue
        raw_cid = item_dict.get("compound_id")
        cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else None
        raw_name = item_dict.get("iupac_name")
        name = str(raw_name).strip() if raw_name is not None else ""
        if name:
            entries.append((cid, name))
        else:
            err_out: Dict[str, str] = {
                "iupac_name": name,
                "error": "Empty IUPAC name provided.",
            }
            if cid is not None:
                err_out["compound_id"] = cid
            empty_item_errors.append(err_out)

    for raw_name in iupac_names or []:
        name = str(raw_name).strip()
        if name:
            entries.append((None, name))

    if not entries:
        if empty_item_errors:
            return {"resolved": [], "errors": empty_item_errors}
        return {"resolved": [], "errors": [{"iupac_name": "", "error": "No IUPAC names provided."}]}

    name_to_key = {name: _normalize_iupac_cache_key(name) for _, name in entries}
    keys_and_names = [(key, key) for key in dict.fromkeys(name_to_key.values())]
    effective_timeout = _OPSIN_TIMEOUT_S if timeout_s is None else float(timeout_s)
    effective_neg_max = min(_IUPAC_NEGATIVE_CACHE_MAX_SIZE, _IUPAC_CACHE_MAX_SIZE)

    batch_res = opsin_runner.resolve_names_via_py2opsin(
        keys_and_names,
        cache=_IUPAC_CACHE,
        cache_lock=_OPSIN_LOCK,
        max_cache_size=_IUPAC_CACHE_MAX_SIZE,
        negative_cache=_IUPAC_NEGATIVE_CACHE,
        max_negative_cache_size=effective_neg_max,
        cache_none_on_miss=False,
        timeout_s=effective_timeout,
        semaphore=_OPSIN_SEMAPHORE,
        which_fn=shutil.which,
        home_fn=Path.home,
        tmp_prefix="ae_py2opsin_",
        postprocess_smiles=_canonicalize_opsin_smiles,
        ensure_java_fn=_ensure_java_in_path,
        invoke_fn=_invoke_py2opsin_with_timeout,
    )

    resolved: List[Dict[str, str]] = []
    errors: List[Dict[str, str]] = []
    for cid, name in entries:
        key = name_to_key[name]
        if key in batch_res.cached_hits:
            entry_out: Dict[str, str] = {"iupac_name": name, "smiles": batch_res.cached_hits[key]}
            if cid is not None:
                entry_out["compound_id"] = cid
            resolved.append(entry_out)
        elif key in batch_res.fresh_results:
            entry_out = {"iupac_name": name, "smiles": batch_res.fresh_results[key]}
            if cid is not None:
                entry_out["compound_id"] = cid
            resolved.append(entry_out)
        else:
            err_text = (
                batch_res.cached_errors.get(key)
                or batch_res.parse_errors.get(key)
                or batch_res.io_errors.get(key)
                or "OPSIN could not parse IUPAC name"
            )
            err_out = {"iupac_name": name, "error": err_text}
            if cid is not None:
                err_out["compound_id"] = cid
            errors.append(err_out)

    return {"resolved": resolved, "errors": empty_item_errors + errors}


def build_iupac_to_smiles_tool(**_: Any) -> Any:
    """Build the LangChain StructuredTool for IUPAC-to-SMILES resolution via py2opsin."""
    from langchain_core.tools import StructuredTool

    def _run_resolve(
        iupac_names: Optional[List[str]] = None,
        items: Optional[List[Any]] = None,
    ) -> str:
        res = resolve_iupac_batch(iupac_names=iupac_names, items=items)
        return json.dumps(res, ensure_ascii=False, indent=2)

    return StructuredTool.from_function(
        func=_run_resolve,
        name="resolve_iupac_to_smiles",
        description=(
            "Convert a batch of IUPAC chemical names into canonical SMILES strings using local "
            "OPSIN "
            "(py2opsin) + RDKit. Useful when SMILES is missing or when cross-checking prose IUPAC "
            "names."
        ),
        args_schema=ResolveIupacBatchInput,
    )


def get_iupac_to_smiles_tool_provider() -> RegisteredToolProvider:
    """Return the RegisteredToolProvider descriptor for IUPAC-to-SMILES resolution."""
    return RegisteredToolProvider(
        name="resolve_iupac_to_smiles",
        build_tool=build_iupac_to_smiles_tool,
        is_applicable=is_iupac_applicable,
        policy_hint=_IUPAC_POLICY_HINT,
        auto_remind=False,
        structured_output_hint=_CHEMISTRY_STRUCTURED_HINT,
    )

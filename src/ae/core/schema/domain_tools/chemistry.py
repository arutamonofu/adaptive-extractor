"""Chemistry-domain extraction tools (lazy-loaded only when declared in schema)."""

from __future__ import annotations

import ast
import functools
import json
import os  # noqa: F401 (re-exported for test monkeypatching)
import re
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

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
_MARKUSH_ATTACHMENT_ROLE_RE = re.compile(
    r"`?\[(?P<token>\*:\d+|\d+\*)\]`?\s*=\s*(?P<role>[^;\n|<]+)"
)
_MARKUSH_NONEXPANDABLE_ROLE_RE = re.compile(
    r"\b(?:polymer\w*|biomolecule\w*|peptide\w*|protein\w*|antibod\w*)\b",
    re.IGNORECASE,
)
_MARKUSH_METAL_ROLE_RE = re.compile(r"^(?:m|metal)\b", re.IGNORECASE)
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


def _is_service_markush_candidate(candidate: str) -> bool:
    """Return True for isolated service tokens such as ``[*:1]`` or ``[*:1].[*:2]``."""
    if not _MARKUSH_DUMMY_RE.search(candidate):
        return False
    try:
        from ae.core.schema.domain_validators import chemistry as dv_chem

        mol, _err = dv_chem._parse_smiles_mol(
            candidate,
            allow_dummy_atoms=True,
            allow_fragments=True,
            allow_coordination_complexes=True,
        )
    except Exception:
        return bool(_MARKUSH_DUMMY_RE.fullmatch(candidate.strip()))
    if mol is None:
        return False
    dummy_atoms = [
        atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0
    ]
    if not dummy_atoms:
        return False
    if mol.GetNumAtoms() == 1:
        return True
    return all(atom.GetDegree() == 0 for atom in dummy_atoms)


def _markush_role_is_non_expandable(role: str) -> bool:
    """Return True when an Attachment Points role denotes a non-expandable cap."""
    cleaned = role.strip().strip("`*_ ").strip().lower()
    if not cleaned:
        return False
    if _MARKUSH_NONEXPANDABLE_ROLE_RE.search(cleaned):
        return True
    return bool(_MARKUSH_METAL_ROLE_RE.match(cleaned))


def _visual_attachment_role_maps(
    doc_text: str,
) -> Tuple[Dict[str, Dict[int, List[str]]], Dict[int, List[str]]]:
    """Extract ``map_num -> role`` mappings from Markdown tables inside ``<visual>``.

    Returns ``(roles_by_candidate, global_roles)`` where ``roles_by_candidate``
    associates a backticked SMILES cell with the roles declared on the same
    table row.  ``global_roles`` is a fallback for tables without SMILES-column
    matching.
    """
    roles_by_candidate: Dict[str, Dict[int, List[str]]] = {}
    global_roles: Dict[int, List[str]] = {}
    for visual in _MARKUSH_VISUAL_BLOCK_RE.finditer(doc_text):
        body = visual.group("body") or ""
        for match in _MARKUSH_ATTACHMENT_ROLE_RE.finditer(body):
            map_num = _parse_attachment_map_num(match.group("token"))
            if map_num is None:
                continue
            role = match.group("role").strip().rstrip("|").strip()
            if role:
                global_roles.setdefault(map_num, []).append(role)

        smiles_col: Optional[int] = None
        attachment_col: Optional[int] = None
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if "|" not in line:
                smiles_col = None
                attachment_col = None
                continue
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            normalized = [
                cell.strip().strip("*_` ").lower() for cell in cells
            ]
            if any("smiles" in cell for cell in normalized) and any(
                "attachment" in cell for cell in normalized
            ):
                smiles_col = next(
                    idx for idx, cell in enumerate(normalized) if "smiles" in cell
                )
                attachment_col = next(
                    idx
                    for idx, cell in enumerate(normalized)
                    if "attachment" in cell
                )
                continue
            if all(
                not cell
                or re.fullmatch(r":?-{2,}:?", cell.replace(" ", ""))
                for cell in cells
            ):
                continue
            if smiles_col is None or attachment_col is None:
                continue
            if len(cells) <= max(smiles_col, attachment_col):
                continue
            smiles_cell = cells[smiles_col]
            code = _MARKUSH_BACKTICK_SPAN_RE.search(smiles_cell)
            candidate = (
                code.group(1).strip()
                if code
                else smiles_cell.strip().strip("`").strip()
            )
            if not _MARKUSH_DUMMY_RE.search(candidate):
                continue
            per_candidate = roles_by_candidate.setdefault(candidate, {})
            for match in _MARKUSH_ATTACHMENT_ROLE_RE.finditer(
                cells[attachment_col]
            ):
                map_num = _parse_attachment_map_num(match.group("token"))
                if map_num is None:
                    continue
                role = match.group("role").strip().strip("|").strip()
                if role:
                    per_candidate.setdefault(map_num, []).append(role)
    return roles_by_candidate, global_roles


def _visual_backtick_markush_candidates(doc_text: str) -> Optional[List[str]]:
    """Return backticked visual SMILES when every dummy lies inside such spans.

    Returns ``None`` when at least one Markush dummy in ``doc_text`` lies outside
    a backticked span of a ``<visual>`` block (or when there are no dummies).
    Isolated service tokens from an ``Attachment Points`` column are ignored as
    candidates because they have degree 0 and carry no scaffold.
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
            if candidate and not _is_service_markush_candidate(candidate):
                candidates.append(candidate)
    if not spans:
        return None
    if not all(
        any(start <= dummy.start() and dummy.end() <= end for start, end in spans)
        for dummy in dummy_matches
    ):
        return None
    return candidates


def _markush_dummies_are_substitutable(
    candidates: List[str],
    roles_by_candidate: Optional[Dict[str, Dict[int, List[str]]]] = None,
    global_roles: Optional[Dict[int, List[str]]] = None,
) -> bool:
    """Return True if at least one parsed dummy is a real Markush attachment site.

    Standalone service tokens (degree 0) are ignored.  Dummies with degree 1 or
    2 are accepted unless their Attachment Points role denotes a non-expandable
    cap (polymer/biomolecule/peptide/protein/antibody/metal) or their degree is
    >= 3 (generic metal coordination center).  Any parse failure of a
    non-trivial SMILES falls back to ``True`` so a genuine Markush scaffold is
    never lost.
    """
    try:
        from ae.core.schema.domain_validators import chemistry as dv_chem
    except Exception:
        return True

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
        dummy_atoms = [
            atom for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0
        ]
        if not dummy_atoms:
            return True
        if mol.GetNumAtoms() == 1 or all(
            atom.GetDegree() == 0 for atom in dummy_atoms
        ):
            continue

        per_candidate = (
            roles_by_candidate.get(candidate)
            if roles_by_candidate
            else None
        )
        for atom in dummy_atoms:
            degree = atom.GetDegree()
            if degree not in (1, 2):
                continue
            map_num = atom.GetAtomMapNum() or int(atom.GetIsotope())
            roles: List[str] = []
            if per_candidate and map_num in per_candidate:
                roles = per_candidate[map_num]
            elif global_roles and map_num in global_roles:
                roles = global_roles[map_num]
            if roles and any(
                _markush_role_is_non_expandable(role) for role in roles
            ):
                continue
            return True

    return False


def is_markush_applicable(doc_text: str) -> bool:
    """Return True if ``doc_text`` contains an active Markush scaffold/series.

    Suppresses false triggers when a single incidental ``[*:n]`` dummy appears
    solely inside an unreferenced ``<visual>`` block without R-group/Markush context.
    When all dummies live in backticked visual blocks/tables, their RDKit
    degrees and Attachment Points roles decide: degree 1/2 sites without a
    non-expandable cap role are Markush attachment points, whereas degree >= 3
    or polymer/biomolecule/metal-capped dummies are not.
    """
    if not doc_text:
        return False
    doc_text = re.sub(r"<!--.*?-->", "", doc_text, flags=re.S)
    all_matches = list(_MARKUSH_DUMMY_RE.finditer(doc_text))
    if not all_matches:
        return False

    visual_candidates = _visual_backtick_markush_candidates(doc_text)
    if visual_candidates is not None:
        roles_by_candidate, global_roles = _visual_attachment_role_maps(doc_text)
        return _markush_dummies_are_substitutable(
            visual_candidates,
            roles_by_candidate=roles_by_candidate,
            global_roles=global_roles,
        )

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


# ---------------------------------------------------------------------------
# Deterministic coordination-complex demetallation
# ---------------------------------------------------------------------------
#
# This algorithm is strictly rule-based (element identity, bond order, and
# valence bookkeeping).  It intentionally contains no per-ligand name tables.


@functools.lru_cache(maxsize=1)
def _metal_element_symbols() -> Tuple[str, ...]:
    """Return metal element symbols (periodic table minus the organic/non-metal set)."""
    from ae.core.schema.domain_validators.chemistry import _NON_METAL_ATOMIC_NUMS

    try:
        from rdkit import Chem
    except ImportError:
        return ()

    table = Chem.GetPeriodicTable()
    symbols: List[str] = []
    for atomic_num in range(1, 119):
        if atomic_num in _NON_METAL_ATOMIC_NUMS:
            continue
        sym = table.GetElementSymbol(atomic_num)
        if sym:
            symbols.append(sym)
    return tuple(sorted(set(symbols), key=len, reverse=True))


def _repair_bare_metal_symbols(smiles: str) -> str:
    """Bracket bare metal element symbols outside existing ``[...]`` atoms.

    Only symbols matching the exact periodic-table capitalization are repaired,
    so ordinary organic-subset tokens (``C``, ``N``, ``O``, ``Cl``, ``Br`` ...)
    are left untouched.
    """
    symbols = _metal_element_symbols()
    if not symbols:
        return smiles
    out: List[str] = []
    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "[":
            end = smiles.find("]", i + 1)
            if end == -1:
                out.append(smiles[i:])
                break
            out.append(smiles[i : end + 1])
            i = end + 1
            continue
        matched = None
        for sym in symbols:
            if smiles.startswith(sym, i):
                matched = sym
                break
        if matched is not None:
            out.append(f"[{matched}]")
            i += len(matched)
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _is_pseudo_metal_dummy_atom(atom: Any, dative_types: set[Any]) -> bool:
    """Return True for a generic dummy atom behaving as a coordination metal center."""
    if atom.GetAtomicNum() != 0:
        return False
    if atom.GetFormalCharge() > 0 or atom.GetDegree() >= 3:
        return True
    atom_idx = atom.GetIdx()
    return any(
        bond.GetBondType() in dative_types and bond.GetEndAtomIdx() == atom_idx
        for bond in atom.GetBonds()
    )


def _has_demetallation_coordination_context(
    raw: Any,
    dv_chem: Any,
    Chem: Any,
    *,
    include_salt_metals: bool = False,
) -> bool:
    """Return True when an unsanitized mol has metal/dative/coordination context."""
    if dv_chem._has_dative_bond(raw):
        return True
    if include_salt_metals:
        if dv_chem._has_metal_atom(raw):
            return True
    elif dv_chem._has_coordination_metal_atom(raw):
        return True
    dative_types = dv_chem._dative_bond_types(Chem)
    return any(
        _is_pseudo_metal_dummy_atom(atom, dative_types)
        for atom in raw.GetAtoms()
    )


def _is_bare_cp_ring_fragment(fragment: str, Chem: Any) -> bool:
    """Return True for an isolated bare 5-carbon aromatic ring needing Cp-anion form."""
    raw = Chem.MolFromSmiles(fragment, sanitize=False)
    if raw is None or raw.GetNumAtoms() != 5 or raw.GetNumBonds() != 5:
        return False
    for atom in raw.GetAtoms():
        if (
            atom.GetAtomicNum() != 6
            or not atom.GetIsAromatic()
            or atom.GetFormalCharge() != 0
            or atom.GetDegree() != 2
        ):
            return False
    if not all(
        bond.GetBondType() == Chem.BondType.AROMATIC
        for bond in raw.GetBonds()
    ):
        return False
    try:
        Chem.SanitizeMol(Chem.Mol(raw))
    except Exception as exc:
        text = str(exc).lower()
        return "kekul" in text or type(exc).__name__.lower().startswith("kekul")
    return False


def _normalize_demetallation_cp_fragment(
    smiles: str,
    dv_chem: Any,
    Chem: Any,
) -> Tuple[str, bool]:
    """Normalize disconnected bare ``c1cccc1`` in a metal complex to ``c1cc[cH-]c1``."""
    raw = Chem.MolFromSmiles(smiles, sanitize=False)
    if raw is None:
        return smiles, False
    if not _has_demetallation_coordination_context(
        raw, dv_chem, Chem, include_salt_metals=False
    ):
        return smiles, False
    parts = smiles.split(".")
    normalized_parts: List[str] = []
    changed = False
    for part in parts:
        if _is_bare_cp_ring_fragment(part, Chem):
            normalized_parts.append("c1cc[cH-]c1")
            changed = True
        else:
            normalized_parts.append(part)
    if not changed:
        return smiles, False
    return ".".join(normalized_parts), True


def _parse_demetallation_mol_detailed(
    clean_smiles: str,
    *,
    repair_bare_metals: bool,
) -> Tuple[Optional[Any], str, Optional[str], List[str]]:
    """Parse a SMILES for demetallation, returning all preprocessing warnings."""
    from ae.core.schema.domain_validators import chemistry as dv_chem

    warnings: List[str] = []

    def _add_warning(code: str) -> None:
        if code not in warnings:
            warnings.append(code)

    try:
        from rdkit import Chem
    except ImportError:
        Chem = None

    effective = clean_smiles
    if Chem is not None:
        effective, cp_changed = _normalize_demetallation_cp_fragment(
            effective, dv_chem, Chem
        )
        if cp_changed:
            _add_warning("aromatic_anion_charge_delocalization")

    mol, err = dv_chem._parse_smiles_mol(
        effective,
        allow_dummy_atoms=True,
        allow_fragments=True,
        allow_coordination_complexes=True,
    )
    if mol is not None:
        return mol, effective, None, warnings
    if not repair_bare_metals:
        return None, effective, err, warnings

    repaired = _repair_bare_metal_symbols(effective)
    if repaired != effective:
        _add_warning("bare_metal_repair_used")
    else:
        repaired = effective

    if Chem is not None:
        repaired, cp_changed_after_repair = _normalize_demetallation_cp_fragment(
            repaired, dv_chem, Chem
        )
        if cp_changed_after_repair:
            _add_warning("aromatic_anion_charge_delocalization")

    if repaired != effective:
        mol, err2 = dv_chem._parse_smiles_mol(
            repaired,
            allow_dummy_atoms=True,
            allow_fragments=True,
            allow_coordination_complexes=True,
        )
        if mol is not None:
            return mol, repaired, None, warnings
        err = err2 or err
    else:
        repaired = effective

    if Chem is None:
        return None, repaired, err, warnings

    raw = Chem.MolFromSmiles(repaired, sanitize=False)
    if raw is None:
        return None, repaired, err, warnings

    if not _has_demetallation_coordination_context(
        raw, dv_chem, Chem, include_salt_metals=True
    ):
        return None, repaired, err, warnings

    flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
    sanitized = False
    try:
        Chem.SanitizeMol(raw, flags)
        raw.UpdatePropertyCache(strict=False)
        sanitized = True
    except Exception:
        sanitized = False
    if not sanitized:
        raw_meta = Chem.MolFromSmiles(repaired, sanitize=False)
        if raw_meta is not None:
            meta_flags = flags ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
            try:
                Chem.SanitizeMol(raw_meta, meta_flags)
                raw_meta.UpdatePropertyCache(strict=False)
                raw = raw_meta
                sanitized = True
            except Exception:
                sanitized = False
    if not sanitized:
        try:
            raw.UpdatePropertyCache(strict=False)
        except Exception:
            pass
    return raw, repaired, None, warnings


def _parse_demetallation_mol(
    clean_smiles: str,
    *,
    repair_bare_metals: bool,
) -> Tuple[Optional[Any], str, Optional[str], Optional[str]]:
    """Parse a SMILES for demetallation, optionally repairing bare metal symbols.

    Returns ``(mol, effective_input, parse_error, repair_warning)``.
    """
    mol, effective, err, warnings = _parse_demetallation_mol_detailed(
        clean_smiles,
        repair_bare_metals=repair_bare_metals,
    )
    return mol, effective, err, (warnings[0] if warnings else None)


def _demetallate_result(
    *,
    status: str,
    smiles: Optional[str] = None,
    removed_metals: Optional[List[str]] = None,
    warnings: Optional[List[str]] = None,
    error: Optional[str] = None,
    candidate_smiles: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "smiles": smiles,
        "status": status,
        "removed_metals": list(removed_metals or []),
        "warnings": list(warnings or []),
        "error": error,
        "candidate_smiles": candidate_smiles,
    }


def _collect_metal_atom_indices(
    mol: Any,
    *,
    target_metal: Optional[str] = None,
    allow_dummy_metal: bool,
    dative_types: set[Any],
    non_metal_atomic_nums: Any,
) -> Tuple[List[int], List[int], List[int]]:
    """Collect ``(metal_indices, dummy_metal_indices, ordinary_dummy_indices)``.

    Rule-based only: coordination metal elements (atomic number outside the
    non-metal set, excluding alkali/alkaline-earth salt counterions when no
    explicit ``target_metal`` is requested), plus generic Markush dummy atoms
    ``[*:n]`` when they behave as a coordination center.  A dummy is a
    pseudo-metal when ``allow_dummy_metal`` is enabled and it carries a
    positive formal charge, receives a dative bond, or has coordination degree
    ``>= 3`` (ordinary terminal/linking R-group dummies have degree 1 or 2).

    When ``target_metal`` is given explicitly, all metal elements remain
    eligible so the caller can select the requested metal (including salt
    counterions such as ``Na``).
    """
    dummy_metal_indices: List[int] = []
    ordinary_dummy_indices: List[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        idx = atom.GetIdx()
        is_dummy_metal = False
        if allow_dummy_metal:
            if atom.GetFormalCharge() > 0 or atom.GetDegree() >= 3:
                is_dummy_metal = True
            else:
                for bond in atom.GetBonds():
                    if (
                        bond.GetBondType() in dative_types
                        and bond.GetEndAtomIdx() == idx
                    ):
                        is_dummy_metal = True
                        break
        if is_dummy_metal:
            dummy_metal_indices.append(idx)
        else:
            ordinary_dummy_indices.append(idx)

    if target_metal is not None:
        metal_indices = [
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() not in non_metal_atomic_nums
        ]
    else:
        from ae.core.schema.domain_validators.chemistry import (
            _is_coordination_metal_atom,
        )

        metal_indices = [
            atom.GetIdx()
            for atom in mol.GetAtoms()
            if _is_coordination_metal_atom(atom)
        ]
    metal_indices.extend(dummy_metal_indices)
    return metal_indices, dummy_metal_indices, ordinary_dummy_indices


def _is_pyrrole_like_azole_donor(
    mol: Any,
    donor_idx: int,
    info: Dict[str, Any],
    state: Dict[str, Any],
    excluded_idxs: set[int],
    Chem: Any,
) -> bool:
    """Return True for a pyrrole-like aromatic N whose metal bond replaced N-H/R.

    Pyridine-like azole nitrogens donate a lone pair (L-type) and remain valid
    neutral aromatic ``n`` after the metal bond is removed.  A pyrrole-like
    aromatic N in a five-membered ring contributes two pi electrons; if its
    only exocyclic substituent was the metal center, neutral restoration needs
    an explicit H (``protonate``) or the deprotonated azolate ``[n-]``
    (``preserve``), otherwise kekulization fails.
    """
    if str(state.get("symbol")) != "N":
        return False
    if not bool(state.get("aromatic")):
        return False
    if int(state.get("total_hs", 0)) > 0:
        return False
    remaining = info.get("remaining_neighbor_idxs") or []
    if len(remaining) != 2:
        return False
    ring_info = mol.GetRingInfo()
    five_rings = [
        ring
        for ring in ring_info.AtomRings()
        if donor_idx in ring and len(ring) == 5
    ]
    if not five_rings:
        return False
    ring = five_rings[0]
    ring_set = set(ring)
    if any(nb not in ring_set for nb in remaining):
        return False
    donor = mol.GetAtomWithIdx(donor_idx)
    if not all(
        bond.GetBondType() == Chem.BondType.AROMATIC
        for bond in donor.GetBonds()
        if bond.GetOtherAtomIdx(donor_idx) in ring_set
    ):
        return False

    # If the same azole ring already contains a pyrrole-like (2-electron)
    # heteroatom -- aromatic N with H/exocyclic substituent, or O/S/Se/Te --
    # then this donor is the pyridine-like (1-electron) nitrogen (L-type).
    for idx in ring:
        if idx == donor_idx:
            continue
        atom = mol.GetAtomWithIdx(idx)
        if not atom.GetIsAromatic():
            continue
        symbol = atom.GetSymbol()
        has_exocyclic = any(
            nb not in ring_set and nb not in excluded_idxs
            for nb in (
                bond.GetOtherAtomIdx(idx) for bond in atom.GetBonds()
            )
        )
        if symbol == "N":
            total_hs = int(atom.GetTotalNumHs())
            if total_hs > 0 or has_exocyclic:
                return False
        elif symbol in {"O", "S", "Se", "Te"}:
            return False
    return True


def _is_amide_like_donor(
    mol: Any,
    donor_idx: int,
    excluded_idxs: set[int],
    Chem: Any,
) -> bool:
    """Return True if a donor N is attached to a carbonyl/thiocarbonyl/sulfonyl center."""
    donor = mol.GetAtomWithIdx(donor_idx)
    for bond in donor.GetBonds():
        nb_idx = bond.GetOtherAtomIdx(donor_idx)
        if nb_idx in excluded_idxs:
            continue
        nb = mol.GetAtomWithIdx(nb_idx)
        nb_z = nb.GetAtomicNum()
        if nb_z == 6:
            for other_bond in nb.GetBonds():
                if other_bond.GetOtherAtomIdx(nb_idx) == donor_idx:
                    continue
                if other_bond.GetBondType() != Chem.BondType.DOUBLE:
                    continue
                if other_bond.GetOtherAtom(nb).GetAtomicNum() in (7, 8, 16):
                    return True
        elif nb_z in (15, 16):
            for other_bond in nb.GetBonds():
                if other_bond.GetOtherAtomIdx(nb_idx) == donor_idx:
                    continue
                if (
                    other_bond.GetBondType() == Chem.BondType.DOUBLE
                    and other_bond.GetOtherAtom(nb).GetAtomicNum() == 8
                ):
                    return True
    return False


def _classify_demetallation_donor(
    mol: Any,
    donor_idx: int,
    info: Dict[str, Any],
    state: Dict[str, Any],
    excluded_idxs: set[int],
    Chem: Any,
) -> str:
    """Classify a metal-bound donor as ``"L"`` (neutral lone-pair) or ``"X"`` (anionic)."""
    symbol = str(state["symbol"])
    atomic_num = int(state["atomic_num"])
    formal_charge = int(state["formal_charge"])
    aromatic = bool(state["aromatic"])
    total_hs = int(state["total_hs"])
    rem_bo = float(info.get("rem_bo", 0.0))
    neighbor_count = len(info.get("remaining_neighbor_idxs") or [])
    covalent_order = float(info.get("covalent_order", 0.0))
    dative = bool(info.get("dative"))

    # Halides are always X-type (anionic or covalently bound leaving group).
    if atomic_num in (9, 17, 35, 53):
        return "X"
    # An explicitly anionic donor (phenolate, carboxylate, thiolate, amide,
    # halide, deprotonated Cp, ...) is X-type, regardless of DATIVE/SINGLE.
    if formal_charge < 0:
        return "X"
    # A neutral pyrrole-like azole N whose ring position was capped by the
    # metal (replacing H/substituent) is an X-type azolate donor even if the
    # input drew the metal bond as dative.
    if (
        formal_charge == 0
        and symbol == "N"
        and aromatic
        and _is_pyrrole_like_azole_donor(
            mol, donor_idx, info, state, excluded_idxs, Chem
        )
    ):
        return "X"
    # A dative bond from a neutral donor carries an intact lone pair (L-type).
    if dative and formal_charge == 0:
        return "L"
    # Positively charged donors are charge-separated L-type donors; any excess
    # formal charge is normalized during restoration.
    if formal_charge > 0:
        return "L"

    if symbol == "N":
        if aromatic:
            if _is_pyrrole_like_azole_donor(
                mol, donor_idx, info, state, excluded_idxs, Chem
            ):
                return "X"
            return "L"
        # Terminal metal nitride (M#N) is an X3-type ligand.
        if neighbor_count == 0 and total_hs == 0 and covalent_order >= 2.0 - 1e-6:
            return "X"
        if total_hs == 0 and rem_bo <= 2.0 + 1e-6:
            # Deprotonated amide/hydroxamate/sulfonamide N is X-type.
            if _is_amide_like_donor(mol, donor_idx, excluded_idxs, Chem):
                return "X"
            # Bracket ``[N]`` with no H denotes a deprotonated amine X-donor;
            # a bare neutral amine (``N``/``NR2``) keeps its implicit H and is
            # an L-type lone-pair donor.
            if bool(state.get("no_implicit")):
                return "X"
            return "L"
        # Amine/imide/nitrile neutral lone-pair donor.
        return "L"

    if symbol == "O":
        if neighbor_count == 0:
            # Water/coordinated H2O is L; oxo/hydroxide is X.
            return "L" if total_hs >= 2 else "X"
        # Carbonyl O, ether, alcohol dative (>=2 remaining bond order or
        # two non-metal neighbors) are L-type.
        if rem_bo >= 2.0 - 1e-6 or neighbor_count >= 2:
            return "L"
        # Phenolate/alkoxide/carboxylate single-bonded O without H.
        return "X"

    if symbol == "S":
        # Preserve a protonated thiol/thioether if the H is already present;
        # otherwise only thioether-like (rem_bo >= 2) is L-type.
        if total_hs > 0 and neighbor_count >= 1:
            return "L"
        if rem_bo >= 2.0 - 1e-6:
            return "L"
        return "X"

    if symbol == "P":
        return "L"

    if symbol == "C":
        # Isocyanide/carbanion/Cp carbon donors are X-type (Cp handled as a
        # special case before this classifier is applied).
        return "X"

    return "X" if covalent_order > 0 else "L"


def _can_protonate_x_donor(
    symbol: str,
    neighbor_count: int,
    total_hs: int,
    formal_charge: int,
) -> bool:
    """Return True if an X-type donor can be restored to a neutral protonated form."""
    if symbol not in {"N", "O", "S"}:
        return False
    if neighbor_count == 0 and total_hs == 0:
        return False
    if symbol == "O" and neighbor_count == 0 and formal_charge <= -2:
        return False
    return True


def _x_donor_protonated_h_count(
    symbol: str,
    rem_bo: float,
    total_hs: int,
    aromatic: bool,
) -> int:
    """Compute the explicit H count restoring an X-type donor to neutral form."""
    if symbol == "N" and aromatic:
        return total_hs + 1
    nominal_valence = 3 if symbol == "N" else 2
    return max(total_hs, int(round(nominal_valence - rem_bo)))


def _positive_donor_can_neutralize(
    symbol: str,
    rem_bo: float,
    total_hs: int,
    aromatic: bool,
) -> bool:
    """Return True if a positively charged donor has an accessible neutral valence state."""
    if symbol == "N":
        neutral_valence = 3.0
    elif symbol == "O":
        neutral_valence = 2.0
    elif symbol == "P":
        neutral_valence = 3.0
    elif symbol == "S":
        neutral_valence = 2.0
    else:
        return False
    # For aromatic [nH]+, rem_bo already counts the aromatic ring bonds; the
    # explicit H still makes the donor a genuine pyridinium cation.
    return (rem_bo + float(total_hs)) <= neutral_valence + 1e-6


def _stripped_inorganic_fragments(mol: Any, Chem: Any) -> Tuple[Any, bool]:
    """Remove carbon-free (inorganic counterion/residual) fragments when safe.

    A fragment is considered organic if it contains at least one carbon atom.
    If no carbon-containing fragment remains, ``mol`` is returned unchanged so
    an all-inorganic target is never lost.
    """
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if len(frags) <= 1:
        return mol, False
    kept = [
        frag
        for frag in frags
        if any(atom.GetAtomicNum() == 6 for atom in frag.GetAtoms())
    ]
    if not kept or len(kept) == len(frags):
        return mol, False
    combined = Chem.Mol(kept[0])
    for frag in kept[1:]:
        combined = Chem.CombineMols(combined, frag)
    return combined, True


def _demetallate_coordination_uncached(
    clean_smiles: str,
    target_metal: Optional[str],
    isomeric: bool,
    remove_disconnected_metals: bool,
    allow_dummy_metal: bool,
    repair_bare_metals: bool,
    strict: bool,
    x_donor_protonation: str = "preserve",
    strip_inorganic_fragments: bool = False,
) -> Dict[str, Any]:
    from ae.core.schema.domain_validators import chemistry as dv_chem

    warnings: List[str] = []

    def _warn(code: str) -> None:
        if code not in warnings:
            warnings.append(code)

    validated_mol, _effective_input, parse_err, parse_warnings = (
        _parse_demetallation_mol_detailed(
            clean_smiles,
            repair_bare_metals=repair_bare_metals,
        )
    )
    if validated_mol is None:
        return _demetallate_result(
            status="invalid_smiles",
            warnings=warnings,
            error=parse_err or f"invalid SMILES syntax or valence: {clean_smiles!r}",
        )
    for parse_warning in parse_warnings:
        _warn(parse_warning)

    try:
        Chem, _ = dv_chem._import_rdkit()
    except RuntimeError as exc:
        return _demetallate_result(
            status="unsupported_graph",
            warnings=warnings,
            error=str(exc),
        )

    # Work on an unsanitized graph so aromatic bonds/flags are not left in a
    # partially kekulized state by the coordination-complex fallback sanitizer.
    mol = validated_mol
    raw_working = None
    try:
        raw_working = Chem.MolFromSmiles(_effective_input, sanitize=False)
    except Exception:
        raw_working = None
    if raw_working is not None:
        try:
            Chem.FastFindRings(raw_working)
        except Exception:
            pass
        try:
            raw_working.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        mol = raw_working

    dative_types = dv_chem._dative_bond_types(Chem)
    non_metal_nums = dv_chem._NON_METAL_ATOMIC_NUMS

    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass

    metal_indices, _dummy_metal_indices, ordinary_dummy_indices = (
        _collect_metal_atom_indices(
            mol,
            target_metal=target_metal,
            allow_dummy_metal=allow_dummy_metal,
            dative_types=dative_types,
            non_metal_atomic_nums=non_metal_nums,
        )
    )
    ordinary_dummies = [mol.GetAtomWithIdx(idx) for idx in ordinary_dummy_indices]
    if ordinary_dummies:
        labels = []
        for atom in ordinary_dummies:
            if atom.GetAtomMapNum():
                labels.append(f"[*:{atom.GetAtomMapNum()}]")
            elif atom.GetIsotope():
                labels.append(f"[{atom.GetIsotope()}*]")
            else:
                labels.append("*")
        candidate = None
        try:
            candidate = Chem.MolToSmiles(
                Chem.Mol(validated_mol), canonical=True, isomericSmiles=isomeric
            )
        except Exception:
            candidate = None
        return _demetallate_result(
            status="unsupported_graph",
            warnings=warnings,
            error=(
                "unresolved Markush/dummy atom(s) "
                f"{', '.join(dict.fromkeys(labels))} are not metal centers and are not removed"
            ),
            candidate_smiles=candidate,
        )

    metal_atoms = [mol.GetAtomWithIdx(idx) for idx in metal_indices]

    if not metal_atoms:
        try:
            canon = Chem.MolToSmiles(
                Chem.Mol(validated_mol), canonical=True, isomericSmiles=isomeric
            )
        except Exception as exc:
            return _demetallate_result(
                status="ambiguous",
                warnings=warnings,
                error=f"failed to canonicalize metal-free SMILES: {exc}",
            )
        status = (
            "already_demetallated"
            if dv_chem._has_dative_bond(validated_mol)
            else "no_metal"
        )
        return _demetallate_result(
            status=status,
            smiles=canon,
            warnings=warnings,
            candidate_smiles=canon,
        )

    other_metals: List[Any] = []
    if target_metal is not None:
        target_lower = target_metal.strip().lower()
        selected: List[Any] = []
        for atom in metal_atoms:
            if atom.GetAtomicNum() == 0:
                # Generic dummy metal centers represent the target metal placeholder.
                selected.append(atom)
            elif atom.GetSymbol().strip().lower() == target_lower:
                selected.append(atom)
            else:
                other_metals.append(atom)
        if other_metals:
            for atom in other_metals:
                _warn(f"untargeted_metal:{atom.GetSymbol()}")
            _warn("untargeted_metal_remaining")
        if not selected:
            try:
                canon = Chem.MolToSmiles(
                    Chem.Mol(validated_mol), canonical=True, isomericSmiles=isomeric
                )
            except Exception:
                canon = None
            return _demetallate_result(
                status="no_metal",
                smiles=canon,
                warnings=warnings,
                candidate_smiles=canon,
            )
    else:
        selected = metal_atoms

    if len(selected) > 1 and strict:
        _warn("multiple_metal_centers")
        candidate = None
        try:
            alt = _demetallate_coordination_uncached(
                clean_smiles,
                target_metal,
                isomeric,
                remove_disconnected_metals,
                allow_dummy_metal,
                repair_bare_metals,
                False,
                x_donor_protonation,
                strip_inorganic_fragments,
            )
            if alt.get("status") in {"ok", "already_demetallated", "no_metal"}:
                alt_smiles = alt.get("smiles")
                if isinstance(alt_smiles, str) and alt_smiles:
                    candidate = alt_smiles
        except Exception:
            candidate = None
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error=(
                f"multiple metal centers ({len(selected)}) require unambiguous "
                "single-center demetallation"
            ),
            candidate_smiles=candidate,
        )

    selected_idxs = {atom.GetIdx() for atom in selected}

    # Detect exocyclic metal-carbene double bonds to aromatic rings before any edits.
    for m_idx in sorted(selected_idxs):
        m_atom = mol.GetAtomWithIdx(m_idx)
        for bond in m_atom.GetBonds():
            if bond.GetBondType() in dative_types:
                continue
            other_idx = bond.GetOtherAtomIdx(m_idx)
            if other_idx in selected_idxs:
                continue
            other = mol.GetAtomWithIdx(other_idx)
            if other.GetAtomicNum() != 6:
                continue
            is_double = bond.GetBondType() == Chem.BondType.DOUBLE
            if not is_double:
                continue
            aromatic_ring = other.GetIsAromatic() or (
                other.IsInRing()
                and any(nmb.GetIsAromatic() for nmb in other.GetNeighbors())
            )
            if aromatic_ring:
                _warn("carbene_or_aromatic_metal_bond")
                return _demetallate_result(
                    status="unsupported_graph",
                    warnings=warnings,
                    error=(
                        "exocyclic metal-carbene double bond to an aromatic ring "
                        "cannot be demetallated deterministically"
                    ),
                )

    # Snapshot donor atom properties and metal-ligand bond classifications before removal.
    snap: Dict[int, Dict[str, Any]] = {}
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        explicit_hs = int(atom.GetNumExplicitHs())
        try:
            implicit_hs = int(atom.GetNumImplicitHs())
        except Exception:
            implicit_hs = 0
        total_hs = explicit_hs + implicit_hs
        try:
            total_hs = max(total_hs, int(atom.GetTotalNumHs()))
        except Exception:
            pass
        snap[idx] = {
            "symbol": atom.GetSymbol(),
            "atomic_num": atom.GetAtomicNum(),
            "formal_charge": int(atom.GetFormalCharge()),
            "explicit_hs": explicit_hs,
            "implicit_hs": implicit_hs,
            "total_hs": total_hs,
            "aromatic": bool(atom.GetIsAromatic()),
            "no_implicit": bool(atom.GetNoImplicit()),
        }

    donor_info: Dict[int, Dict[str, Any]] = {}
    special_thione_s: set[int] = set()

    for m_idx in sorted(selected_idxs):
        m_atom = mol.GetAtomWithIdx(m_idx)
        for bond in m_atom.GetBonds():
            other_idx = bond.GetOtherAtomIdx(m_idx)
            if other_idx in selected_idxs:
                continue
            other = mol.GetAtomWithIdx(other_idx)
            is_dative = bond.GetBondType() in dative_types
            if not is_dative and other.GetAtomicNum() == 16:
                s_atom = other
                has_double_to_c = False
                for s_bond in s_atom.GetBonds():
                    nb_idx = s_bond.GetOtherAtomIdx(other_idx)
                    if nb_idx == m_idx:
                        continue
                    if (
                        s_bond.GetBondType() == Chem.BondType.DOUBLE
                        and mol.GetAtomWithIdx(nb_idx).GetAtomicNum() == 6
                    ):
                        has_double_to_c = True
                        break
                if has_double_to_c and snap[other_idx]["total_hs"] > 0:
                    special_thione_s.add(other_idx)
                    info = donor_info.setdefault(
                        other_idx,
                        {
                            "dative": False,
                            "covalent_order": 0.0,
                            "covalent_orders": [],
                        },
                    )
                    info["special_thione"] = True
                    continue
            info = donor_info.setdefault(
                other_idx,
                {
                    "dative": False,
                    "covalent_order": 0.0,
                    "covalent_orders": [],
                },
            )
            if is_dative:
                info["dative"] = True
            else:
                try:
                    order = float(bond.GetBondTypeAsDouble())
                except Exception:
                    order = 1.0
                if order <= 0:
                    order = 1.0
                info["covalent_order"] += order
                info["covalent_orders"].append(order)

    # Snapshot each donor's remaining valence after breaking M-L covalent
    # bonds: total remaining bond order, remaining neighbors, and whether all
    # remaining bonds are single (needed to distinguish R2S from C=S thiones).
    for donor_idx, info in donor_info.items():
        donor_atom = mol.GetAtomWithIdx(donor_idx)
        rem_bo = 0.0
        remaining_neighbor_idxs: List[int] = []
        all_remaining_single = True
        for bond in donor_atom.GetBonds():
            nb_idx = bond.GetOtherAtomIdx(donor_idx)
            if nb_idx in selected_idxs:
                continue
            try:
                order = float(bond.GetBondTypeAsDouble())
            except Exception:
                order = 1.0
            rem_bo += order
            remaining_neighbor_idxs.append(nb_idx)
            if bond.GetBondType() != Chem.BondType.SINGLE:
                all_remaining_single = False
        info["rem_bo"] = rem_bo
        info["remaining_neighbor_idxs"] = remaining_neighbor_idxs
        info["all_remaining_single"] = all_remaining_single

    to_remove_idxs = sorted(selected_idxs)
    if not remove_disconnected_metals:
        kept: List[int] = []
        for idx in to_remove_idxs:
            if mol.GetAtomWithIdx(idx).GetDegree() == 0:
                _warn("disconnected_metal_retained")
                continue
            kept.append(idx)
        to_remove_idxs = kept
    removed_metals = [snap[idx]["symbol"] for idx in to_remove_idxs]

    rw = Chem.RWMol(mol)
    for idx in sorted(to_remove_idxs, reverse=True):
        rw.RemoveAtom(idx)

    removed_sorted = sorted(to_remove_idxs)
    removed_set = set(to_remove_idxs)

    def _new_idx(old_idx: int) -> Optional[int]:
        if old_idx in removed_set:
            return None
        return old_idx - sum(1 for r in removed_sorted if r < old_idx)

    for donor_idx, info in donor_info.items():
        new_idx = _new_idx(donor_idx)
        if new_idx is None:
            continue
        atom = rw.GetAtomWithIdx(new_idx)
        state = snap[donor_idx]
        total_hs = int(state["total_hs"])
        symbol = str(state["symbol"])
        formal_charge = int(state["formal_charge"])
        is_aromatic = bool(state["aromatic"])
        rem_bo = float(info.get("rem_bo", 0.0))
        if donor_idx in special_thione_s or info.get("special_thione"):
            atom.SetFormalCharge(int(state["formal_charge"]))
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            _warn("thione_proton_normalization")
            continue

        # Hypervalent protonated tertiary phosphine [PH] with 3 non-metal
        # neighbors: the extra H/charge came from metal coordination.
        if (
            symbol == "P"
            and formal_charge == 0
            and total_hs == 1
            and abs(rem_bo - 3.0) < 1e-6
        ):
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            continue

        # Hypervalent protonated thioether [SH] with two single non-metal
        # neighbors; C=[SH] thiones were already handled above and double
        # bonds are excluded explicitly.
        if (
            symbol == "S"
            and formal_charge == 0
            and total_hs == 1
            and abs(rem_bo - 2.0) < 1e-6
            and bool(info.get("all_remaining_single", False))
        ):
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            continue

        # Covalently written cationic sigma-donor already at neutral saturated
        # valence (R3[N+]-M, R2[S+]-M, R3[P+]-M): drop the formal +1 charge.
        if (
            (
                symbol == "N"
                and formal_charge == 1
                and total_hs == 0
                and abs(rem_bo - 3.0) < 1e-6
            )
            or (
                symbol == "S"
                and formal_charge == 1
                and total_hs == 0
                and abs(rem_bo - 2.0) < 1e-6
            )
            or (
                symbol == "P"
                and formal_charge == 1
                and total_hs == 0
                and abs(rem_bo - 3.0) < 1e-6
            )
        ):
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            continue

        # Neutral dative-only nitrogen with four non-metal bond orders (e.g.
        # an iminium/ammonium donor written C=[N]->M with two additional
        # single bonds): restoring the dative bond leaves a quaternary N that
        # requires formal charge +1 for a valid valence.
        if (
            symbol == "N"
            and formal_charge == 0
            and total_hs == 0
            and bool(info.get("dative"))
            and float(info.get("covalent_order", 0.0)) == 0.0
            and abs(rem_bo - 4.0) < 1e-6
        ):
            atom.SetFormalCharge(1)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            _warn("donor_charge_normalization")
            continue

        # Pre-charged anionic carbon donor written with an ordinary covalent
        # M-C single bond (e.g. charge-separated carbonyl [C-]#[O+]-M): after
        # removing the metal bond, keep the original -1 charge rather than
        # subtracting the coordination bond a second time.
        if (
            symbol == "C"
            and not is_aromatic
            and formal_charge == -1
            and total_hs == 0
            and abs(rem_bo - 3.0) < 1e-6
            and abs(float(info.get("covalent_order", 0.0)) - 1.0) < 1e-6
        ):
            atom.SetFormalCharge(-1)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(0)
            continue

        # Aromatic cyclopentadienyl carbon: 5-membered ring, exactly two
        # remaining ring neighbors (both carbon, no exocyclic substituent),
        # no H, and broken single M-C bond.  Restore the Cp-anion [cH-] site
        # (not a double-bonded M=C carbene nor an N-heterocyclic carbene).
        if (
            symbol == "C"
            and is_aromatic
            and total_hs == 0
            and mol.GetRingInfo().IsAtomInRingOfSize(donor_idx, 5)
        ):
            remaining_neighbors = info.get("remaining_neighbor_idxs") or []
            covalent_orders = info.get("covalent_orders") or []
            broken_bond_is_single = (
                not any(order > 1.0 + 1e-6 for order in covalent_orders)
                and (
                    abs(float(info.get("covalent_order", 0.0)) - 1.0) < 1e-6
                    or (
                        bool(info.get("dative"))
                        and abs(float(info.get("covalent_order", 0.0))) < 1e-6
                    )
                )
            )
            if (
                len(remaining_neighbors) == 2
                and all(
                    mol.GetAtomWithIdx(nb).GetAtomicNum() == 6
                    for nb in remaining_neighbors
                )
                and all(
                    mol.GetRingInfo().IsAtomInRingOfSize(nb, 5)
                    for nb in remaining_neighbors
                )
                and broken_bond_is_single
            ):
                atom.SetFormalCharge(-1)
                atom.SetNoImplicit(True)
                atom.SetNumExplicitHs(1)
                _warn("aromatic_anion_charge_delocalization")
                continue

        donor_kind = _classify_demetallation_donor(
            mol,
            donor_idx,
            info,
            state,
            selected_idxs,
            Chem,
        )
        remaining_neighbors = info.get("remaining_neighbor_idxs") or []

        if donor_kind == "L":
            # L-type donors carry an intact neutral lone pair (pyridine n,
            # imidazole n, amine, imine, phosphine, thioether, carbonyl O).
            # Breaking a covalent/dative M-L bond must not introduce a negative
            # charge on the donor.  Positive charges resulting from a
            # charge-separated representation (e.g. [n+]->[M-]) are normalized
            # to the neutral donor when neutral valence is accessible.
            new_charge = formal_charge
            if new_charge > 0 and _positive_donor_can_neutralize(
                symbol,
                rem_bo,
                total_hs,
                is_aromatic,
            ):
                new_charge = 0
            elif (
                new_charge == 0
                and symbol == "N"
                and total_hs == 0
                and rem_bo > 3.0 + 1e-6
            ):
                # A neutral N with four remaining bond orders (e.g. an
                # iminium/ammonium dative donor) needs formal charge +1.
                new_charge = 1
                _warn("donor_charge_normalization")
            atom.SetFormalCharge(new_charge)
            # Let RDKit recompute any implicit H after metal-bond removal while
            # preserving explicit H such as aromatic [nH].
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(int(state["explicit_hs"]))
            continue

        # X-type donor (anionic or covalent anionic ligand site): either keep
        # the deprotonated formal charge (preserve) or restore the neutral
        # protonated ligand (protonate), as selected by the plugin policy.
        neighbor_count = len(remaining_neighbors)
        if x_donor_protonation == "protonate" and _can_protonate_x_donor(
            symbol, neighbor_count, total_hs, formal_charge
        ):
            target_h = _x_donor_protonated_h_count(
                symbol, rem_bo, total_hs, is_aromatic
            )
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(max(0, int(target_h)))
            continue

        if formal_charge < 0:
            # Do not subtract the coordination bond from an already-anionic
            # donor ([O-]-M, [Cl-]-M, [S-]-M must stay -1, not -2/-3).
            new_charge = formal_charge
        else:
            order = float(info.get("covalent_order", 0.0))
            if order <= 0.0:
                order = 1.0
            new_charge = int(round(float(formal_charge) - order))
        atom.SetFormalCharge(new_charge)
        atom.SetNoImplicit(True)
        atom.SetNumExplicitHs(total_hs)

    if x_donor_protonation == "protonate":
        # Explicit ``protonate`` policy also restores free anionic X-donor
        # fragments (e.g. a disconnected carboxylate/phenolate salt together
        # with a separate metal ion) to their neutral protonated form.
        for donor_idx, state in snap.items():
            if donor_idx in donor_info or donor_idx in removed_set:
                continue
            if int(state["formal_charge"]) >= 0:
                continue
            symbol = str(state["symbol"])
            if symbol not in {"N", "O", "S"}:
                continue
            new_idx = _new_idx(donor_idx)
            if new_idx is None:
                continue
            atom = rw.GetAtomWithIdx(new_idx)
            if symbol == "O" and any(
                nb.GetAtomicNum() == 7 and nb.GetFormalCharge() > 0
                for nb in atom.GetNeighbors()
            ):
                # Nitro/nitroso/N-oxide O- is a charge-separated resonance
                # form, not a deprotonated X-donor ligand site.
                continue
            neighbor_count = atom.GetDegree()
            rem_bo = 0.0
            for bond in atom.GetBonds():
                try:
                    rem_bo += float(bond.GetBondTypeAsDouble())
                except Exception:
                    rem_bo += 1.0
            total_hs = int(state["total_hs"])
            formal_charge = int(state["formal_charge"])
            if not _can_protonate_x_donor(
                symbol, neighbor_count, total_hs, formal_charge
            ):
                continue
            target_h = _x_donor_protonated_h_count(
                symbol, rem_bo, total_hs, bool(state["aromatic"])
            )
            atom.SetFormalCharge(0)
            atom.SetNoImplicit(True)
            atom.SetNumExplicitHs(max(0, int(target_h)))

    out_mol = rw.GetMol()
    if out_mol.GetNumAtoms() == 0:
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error="no ligand atoms remain after demetallation",
        )
    try:
        Chem.SanitizeMol(out_mol)
    except Exception as exc:
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error=f"post-demetallation sanitization failed: {exc}",
        )

    if strip_inorganic_fragments:
        stripped_mol, stripped_changed = _stripped_inorganic_fragments(out_mol, Chem)
        if stripped_changed:
            out_mol = stripped_mol
            _warn("inorganic_fragments_stripped")
            try:
                Chem.SanitizeMol(out_mol)
            except Exception as exc:
                return _demetallate_result(
                    status="ambiguous",
                    warnings=warnings,
                    error=(
                        "post-demetallation sanitization failed after stripping "
                        f"inorganic fragments: {exc}"
                    ),
                )

    if dv_chem._has_coordination_metal_atom(out_mol):
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error="coordination metal atom(s) remain after demetallation",
        )
    if any(atom.GetNumRadicalElectrons() != 0 for atom in out_mol.GetAtoms()):
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error="demetallated graph contains radical electrons",
        )

    for atom in out_mol.GetAtoms():
        if (
            atom.GetAtomicNum() == 6
            and atom.GetIsAromatic()
            and atom.GetFormalCharge() < 0
        ):
            _warn("aromatic_anion_charge_delocalization")
            break

    try:
        canon = Chem.MolToSmiles(out_mol, canonical=True, isomericSmiles=isomeric)
    except Exception as exc:
        return _demetallate_result(
            status="ambiguous",
            warnings=warnings,
            error=f"failed to serialize demetallated graph: {exc}",
        )

    return _demetallate_result(
        status="ok",
        smiles=canon,
        removed_metals=removed_metals,
        warnings=warnings,
        candidate_smiles=canon,
    )


@functools.lru_cache(maxsize=4096)
def _demetallate_coordination_cached(
    clean_smiles: str,
    target_metal: Optional[str],
    isomeric: bool,
    remove_disconnected_metals: bool,
    allow_dummy_metal: bool,
    repair_bare_metals: bool,
    strict: bool,
    x_donor_protonation: str = "preserve",
    strip_inorganic_fragments: bool = False,
) -> Dict[str, Any]:
    return _demetallate_coordination_uncached(
        clean_smiles,
        target_metal,
        isomeric,
        remove_disconnected_metals,
        allow_dummy_metal,
        repair_bare_metals,
        strict,
        x_donor_protonation,
        strip_inorganic_fragments,
    )


def demetallate_coordination_smiles(
    smiles: str,
    *,
    target_metal: Optional[str] = None,
    isomeric: bool = True,
    remove_disconnected_metals: bool = True,
    allow_dummy_metal: bool = True,
    repair_bare_metals: bool = True,
    strict: bool = True,
    x_donor_protonation: Literal["preserve", "protonate"] = "preserve",
    strip_inorganic_fragments: bool = False,
) -> Dict[str, Any]:
    """Deterministically demetallate a coordination-complex SMILES string.

    Every metal-donor bond is classified before removal as L-type (neutral
    lone-pair donor, including aromatic pyridine/imidazole N) or X-type
    (anionic phenolate/carboxylate/thiolate/amide/halide).  L-type donors are
    restored neutral without adding H; X-type donors either keep their anionic
    charge (``x_donor_protonation="preserve"``, the default) or are restored as
    neutral protonated ligands (``"protonate"``).  Inorganic residual fragments
    are kept unless ``strip_inorganic_fragments=True``; even then carbon-free
    fragments are removed only when at least one organic fragment remains.
    """
    if not isinstance(smiles, str):
        return _demetallate_result(
            status="invalid_smiles",
            error=f"expected SMILES string, got {type(smiles).__name__}",
        )
    clean = smiles.strip()
    if not clean:
        return _demetallate_result(status="invalid_smiles", error="empty SMILES string")
    if x_donor_protonation not in {"preserve", "protonate"}:
        return _demetallate_result(
            status="invalid_smiles",
            error=(
                "x_donor_protonation must be 'preserve' or 'protonate', "
                f"got {x_donor_protonation!r}"
            ),
        )

    target_norm = (
        target_metal.strip() if isinstance(target_metal, str) and target_metal.strip() else None
    )
    cached = _demetallate_coordination_cached(
        clean,
        target_norm,
        bool(isomeric),
        bool(remove_disconnected_metals),
        bool(allow_dummy_metal),
        bool(repair_bare_metals),
        bool(strict),
        x_donor_protonation,
        bool(strip_inorganic_fragments),
    )
    # Return a fresh copy so callers cannot mutate cached lists/dict.
    return {
        "smiles": cached["smiles"],
        "status": cached["status"],
        "removed_metals": list(cached["removed_metals"]),
        "warnings": list(cached["warnings"]),
        "error": cached["error"],
        "candidate_smiles": cached["candidate_smiles"],
    }


_DEMETALLATION_POLICY_HINT = (
    "TOOL `demetallate_coordination_smiles`:\n"
    "- Use this deterministic RDKit tool for metal-coordination or DATIVE-bond SMILES when you "
    "need the metal-free ligand/environment representation (for example when `SMILES_type = "
    "'environment'`).\n"
    "- Pass a batch in `items` with `{compound_id, smiles}` entries; optionally set "
    "`target_metal` (or per-item `target_metal`).\n"
    "- The response has exactly `resolved` and `errors`. For `resolved` entries use the returned "
    "canonical metal-free `smiles`; for `errors` entries repair by supplying metal-free ligand "
    "SMILES separated by `.` (or recover the ligand from prose/IUPAC) instead of repeating the "
    "metallated SMILES.\n"
    "- Do not invent ligand structures or manually rewrite coordination graphs when the tool "
    "reports `ambiguous` or `unsupported_graph`."
)


class DemetallateItemInput(BaseModel):
    """Single coordination SMILES item for batch demetallation."""

    compound_id: Optional[str] = Field(
        default=None,
        description="Optional compound identifier matching the target compound row",
    )
    smiles: str = Field(
        description="Coordination-complex or metal-containing SMILES string to demetallate"
    )
    target_metal: Optional[str] = Field(
        default=None,
        description="Optional metal element symbol to target (e.g. 'Tc', 'Re'); others are kept",
    )

    @field_validator("smiles", mode="before")
    @classmethod
    def _coerce_smiles_string(cls, v: Any) -> Any:
        parsed = _parse_json_like_arg(v)
        if isinstance(parsed, str):
            return parsed
        return v


class DemetallateBatchInput(BaseModel):
    """Arguments schema for demetallate_coordination_smiles tool."""

    items: List[DemetallateItemInput] = Field(
        description="List of {compound_id, smiles, target_metal?} entries to demetallate in batch"
    )
    target_metal: Optional[str] = Field(
        default=None,
        description="Optional default metal element symbol applied to all items",
    )
    isomeric: bool = Field(
        default=True,
        description="Whether to preserve stereochemistry in the canonical output SMILES",
    )
    x_donor_protonation: Literal["preserve", "protonate"] = Field(
        default="preserve",
        description=(
            "X-type donor restoration policy: 'preserve' keeps deprotonated anionic "
            "form (e.g. carboxylate [O-]); 'protonate' returns neutral protonated ligand"
        ),
    )
    strip_inorganic_fragments: bool = Field(
        default=False,
        description=(
            "Opt-in removal of carbon-free inorganic counterion/residual fragments while "
            "retaining organic ligand fragment(s)"
        ),
    )

    @field_validator("items", mode="before")
    @classmethod
    def _coerce_items_list(cls, v: Any) -> Any:
        parsed = _parse_json_like_arg(v)
        if isinstance(parsed, dict):
            return [parsed]
        if isinstance(parsed, list):
            return [
                _parse_json_like_arg(item) if isinstance(item, str) else item
                for item in parsed
            ]
        return parsed


def demetallate_batch(
    items: List[Any],
    *,
    target_metal: Optional[str] = None,
    isomeric: bool = True,
    x_donor_protonation: Literal["preserve", "protonate"] = "preserve",
    strip_inorganic_fragments: bool = False,
    **_: Any,
) -> Dict[str, Any]:
    """Demetallate a batch of SMILES items and return strictly ``resolved``/``errors`` keys."""
    resolved: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []

    for raw_item in items or []:
        if isinstance(raw_item, BaseModel):
            item = raw_item.model_dump()
        elif isinstance(raw_item, dict):
            item = raw_item
        else:
            errors.append(
                {
                    "compound_id": "?",
                    "error": f"unsupported item type: {type(raw_item).__name__}",
                }
            )
            continue

        raw_cid = item.get("compound_id")
        cid = str(raw_cid).strip() if raw_cid is not None and str(raw_cid).strip() else ""
        raw_smi = item.get("smiles")
        if not isinstance(raw_smi, str) or not raw_smi.strip():
            errors.append(
                {
                    "compound_id": cid or "?",
                    "error": "smiles must be a non-empty string",
                }
            )
            continue

        item_target = item.get("target_metal")
        effective_target = (
            item_target
            if isinstance(item_target, str) and item_target.strip()
            else target_metal
        )
        res = demetallate_coordination_smiles(
            raw_smi,
            target_metal=effective_target,
            isomeric=isomeric,
            x_donor_protonation=x_donor_protonation,
            strip_inorganic_fragments=strip_inorganic_fragments,
        )
        if res["status"] in {"ok", "already_demetallated", "no_metal"}:
            entry: Dict[str, Any] = {
                "compound_id": cid,
                "smiles": res["smiles"],
                "status": res["status"],
                "removed_metals": res["removed_metals"],
                "warnings": res["warnings"],
            }
            resolved.append(entry)
        else:
            err_entry: Dict[str, Any] = {
                "compound_id": cid or "?",
                "status": res["status"],
                "error": (
                    res["error"]
                    or "demetallation failed; provide metal-free ligand SMILES separated by '.'"
                ),
                "warnings": res["warnings"],
            }
            if res.get("candidate_smiles"):
                err_entry["candidate_smiles"] = res["candidate_smiles"]
            errors.append(err_entry)

    if not resolved and not errors:
        errors.append({"compound_id": "?", "error": "No SMILES items provided."})

    return {"resolved": resolved, "errors": errors}


def build_demetallation_tool(**_: Any) -> Any:
    """Build the LangChain StructuredTool for deterministic coordination demetallation."""
    from langchain_core.tools import StructuredTool

    def _run_demetallate(
        items: List[Any],
        target_metal: Optional[str] = None,
        isomeric: bool = True,
        x_donor_protonation: Literal["preserve", "protonate"] = "preserve",
        strip_inorganic_fragments: bool = False,
    ) -> str:
        norm_items: List[Dict[str, Any]] = []
        for it in items or []:
            if isinstance(it, BaseModel):
                norm_items.append(it.model_dump())
            elif isinstance(it, dict):
                norm_items.append(it)
        res = demetallate_batch(
            norm_items,
            target_metal=target_metal,
            isomeric=isomeric,
            x_donor_protonation=x_donor_protonation,
            strip_inorganic_fragments=strip_inorganic_fragments,
        )
        return json.dumps(res, ensure_ascii=False, indent=2)

    return StructuredTool.from_function(
        func=_run_demetallate,
        name="demetallate_coordination_smiles",
        description=(
            "Deterministically strip metal coordination centers from SMILES strings via "
            "rules-based RDKit valence restoration and return canonical metal-free "
            "ligand/environment SMILES for a batch of compounds."
        ),
        args_schema=DemetallateBatchInput,
    )


def _demetallation_region_text(doc_text: str) -> List[str]:
    """Collect ``<visual>`` bodies and Chemical Entities sections from document text."""
    regions: List[str] = []
    for match in _MARKUSH_VISUAL_BLOCK_RE.finditer(doc_text):
        body = match.group("body") or ""
        if body.strip():
            regions.append(body)
    section_re = re.compile(
        r"(?ims)^[^\n]*Chemical\s+Entities(?:\s+Registry)?[^\n]*\n"
        r"(?P<body>.*?)(?=^\s*#{1,6}\s|\n\s*<visual\b|\Z)"
    )
    for match in section_re.finditer(doc_text):
        body = match.group("body") or ""
        if body.strip():
            regions.append(body)
    return regions


def _iter_smiles_candidates(text: str) -> List[str]:
    """Extract likely SMILES substrings from a visual/entity text block."""
    candidates: List[str] = []
    seen: set[str] = set()

    def _add(raw: str) -> None:
        cleaned = raw.strip().strip("`").strip()
        if len(cleaned) < 3:
            return
        if cleaned.startswith("**") and cleaned.endswith("**"):
            cleaned = cleaned[2:-2].strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            candidates.append(cleaned)

    for match in re.finditer(r"`([^`\n]+)`", text):
        _add(match.group(1))
    for line in text.splitlines():
        if "|" in line:
            for cell in line.split("|"):
                _add(cell)
    # Fallback for unquoted SMILES embedded in visual bodies.
    for match in re.finditer(r"[A-Za-z0-9@+\-\[\]\(\)=#$\\/.:*%<>]+", text):
        _add(match.group(0))
    return candidates


def is_demetallation_applicable(doc_text: str) -> bool:
    """Return True only if visual/Chemical Entities content holds metal or DATIVE SMILES."""
    if not doc_text or not doc_text.strip():
        return False
    from ae.core.schema.domain_validators import chemistry as dv_chem

    regions = _demetallation_region_text(doc_text)
    if not regions:
        return False

    for region in regions:
        for candidate in _iter_smiles_candidates(region):
            mol, _effective, _err, _repair = _parse_demetallation_mol(
                candidate,
                repair_bare_metals=True,
            )
            if mol is None:
                continue
            if dv_chem._has_metal_atom(mol) or dv_chem._has_dative_bond(mol):
                return True
            dative_types = dv_chem._dative_bond_types(
                dv_chem._import_rdkit()[0]
            )
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 0 and (
                    atom.GetFormalCharge() > 0
                    or any(
                        b.GetBondType() in dative_types
                        and b.GetEndAtomIdx() == atom.GetIdx()
                        for b in atom.GetBonds()
                    )
                ):
                    return True
    return False


def get_demetallation_tool_provider() -> RegisteredToolProvider:
    """Return the RegisteredToolProvider descriptor for coordination SMILES demetallation."""
    return RegisteredToolProvider(
        name="demetallate_coordination_smiles",
        build_tool=build_demetallation_tool,
        is_applicable=is_demetallation_applicable,
        policy_hint=_DEMETALLATION_POLICY_HINT,
        auto_remind=False,
        structured_output_hint=_CHEMISTRY_STRUCTURED_HINT,
    )

"""RDKit validation and LLM self-correction for extracted SMILES strings."""

from __future__ import annotations

import logging
import re
from collections import Counter, deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

from pydantic import BaseModel, Field

from ae.core.schema.domain_validators.chemistry import (
    _NON_METAL_ATOMIC_NUMS,
    RDKIT_CAPTURE_LOCK,
    _has_coordination_metal_atom,
    _has_metal_atom,
    ensure_rdkit_logs_disabled,
)
from ae.ingestion.parsers.gemini.client import GeminiClient
from ae.ingestion.parsers.gemini.fitz_lock import FITZ_LOCK
from ae.ingestion.parsers.gemini.schemas import AttachmentPoint, ChemicalEntity
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
    OracleFinding,
    _finding_expected_formulas,
    _is_markush_smiles,
    _parse_oracle_mol,
    _parse_oracle_mol_with_error,
    check_chembl_structure,
    check_chembl_structure_detailed,
    formulas_compatible,
    reverify_entity_with_finding,
    substructure_violations,
    verify_entities_with_oracle,
)

logger = logging.getLogger(__name__)

# Backward-compatible aliases for the process-global RDKit lock and log guard
# defined in ae.core.schema.domain_validators.chemistry.
_RDKIT_CAPTURE_LOCK = RDKIT_CAPTURE_LOCK
# Backward-compatible alias for the process-global PyMuPDF lock.
_FITZ_SVG_LOCK = FITZ_LOCK
_ensure_rdkit_logs_disabled = ensure_rdkit_logs_disabled
_GENERIC_RDKIT_PARSE_ERROR_PREFIX = "invalid SMILES syntax or valence:"


def _has_specific_parse_error(error: Optional[str]) -> bool:
    """True when validator error is already concrete (not generic syntax/valence)."""
    message = str(error or "").strip()
    if not message:
        return False
    return not message.startswith(_GENERIC_RDKIT_PARSE_ERROR_PREFIX)


class SmilesCorrectionItem(BaseModel):
    label: str
    corrected_smiles: str
    trust_drawing: bool = Field(
        default=False,
        description=(
            "Set true when surrounding prose/hints refer to a different compound and "
            "the drawing structure should be kept instead of prose overrides."
        ),
    )
    prose_conflict_reason: Optional[str] = Field(
        default=None,
        description=(
            "Brief explanation when trust_drawing is true due to conflicting prose context."
        ),
    )
    attachment_points: Optional[list[AttachmentPoint]] = Field(
        default=None,
        description=(
            "Updated dummy-atom attachment mappings when corrected_smiles contains "
            "dummy atoms [*:1], [*:2], etc."
        ),
    )


class SmilesCorrectionResponse(BaseModel):
    corrections: list[SmilesCorrectionItem] = Field(default_factory=list)


class VisualRoundTripItem(BaseModel):
    label: str
    matches_drawing: bool = True
    discrepancy: Optional[str] = None
    corrected_smiles: Optional[str] = None


class VisualRoundTripResponse(BaseModel):
    items: list[VisualRoundTripItem] = Field(default_factory=list)


def _read_rdkit_correction_prompt() -> str:
    prompt_file = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "04_parse_visuals"
        / "rdkit_correction.txt"
    )
    return prompt_file.read_text(encoding="utf-8")


def _read_rdkit_coordination_fragment() -> str:
    prompt_file = (
        Path(__file__).resolve().parent.parent
        / "prompts"
        / "04_parse_visuals"
        / "rdkit_correction_coordination.txt"
    )
    return prompt_file.read_text(encoding="utf-8").strip()


def _compose_rdkit_correction_prompt(allow_coordination_complexes: bool) -> str:
    """Append the coordination-complex correction fragment only when enabled."""
    template = _read_rdkit_correction_prompt()
    if not allow_coordination_complexes:
        return template
    fragment = _read_rdkit_coordination_fragment()
    if not fragment or fragment in template:
        return template
    return f"{template.rstrip()}\n\n{fragment}\n"


def _split_rdkit_correction_prompt(template: str) -> tuple[str, str]:
    """Split rdkit_correction.txt into static system_instruction and dynamic user prompt."""
    marker = "\nRe-examine the image(s)"
    if marker in template:
        idx = template.index(marker)
        return template[idx:].strip(), template[:idx].strip()
    return "", template


def _format_prose_hints(finding: Optional[OracleFinding]) -> str:
    """Authoritative prose-derived constraints for a flagged entity (empty if none)."""
    if finding is None:
        return ""
    parts: list[str] = []
    for name, rad_smi in zip(
        finding.expected_substructure_names,
        finding.expected_substructure_smiles,
        strict=True,
    ):
        parts.append(f'must contain substructure "{rad_smi}" (prose name: {name})')
    candidate_formulas = _finding_expected_formulas(finding)
    if candidate_formulas:
        parts.append(
            f"molecular formula must be compatible with {' or '.join(candidate_formulas)}"
        )
    if finding.expected_smiles:
        suffix = f" (InChIKey {finding.expected_inchi_key})" if finding.expected_inchi_key else ""
        parts.append(
            f'the full prose name "{finding.expected_iupac}" resolves to '
            f"{finding.expected_smiles}{suffix}"
        )
    member_iupacs = getattr(finding, "expected_member_iupac", None) or []
    member_smiles = getattr(finding, "expected_member_smiles", None) or []
    if member_iupacs and member_smiles:
        examples = [
            f'"{name}" -> {smi}'
            for name, smi in zip(member_iupacs, member_smiles, strict=True)
        ][:3]
        if examples:
            parts.append(
                "expected series member structures from prose: " + "; ".join(examples)
            )
    if not parts:
        return ""
    return (
        "\n  Prose-derived constraints (authoritative for locants and connectivity): "
        + "; ".join(parts)
        + "."
    )


def _normalize_dummy_atom_charge_syntax(smiles: str) -> str:
    """Move dummy-atom charges before the map colon (``[*:1+]`` -> ``[*+:1]``)."""
    return re.sub(r"\[\*:(\d+)([+-]\d*)\]", r"[*\2:\1]", smiles)


_DATIVE_RING_FALLBACK_NOTE = "coordination_dative_ring_syntax_normalized"


def _normalize_coordination_dative_ring_syntax(smiles: str) -> str:
    """Drop redundant parentheses around dative ring-closure labels (``(->2)`` -> ``->2``)."""
    return re.sub(r"\((->|<-)(\d|%\d{2})\)", r"\1\2", smiles)


def _mark_dative_ring_fallback(ent: Any) -> None:
    """Record that an entity only parsed after dative ring-syntax normalization."""
    notes = (getattr(ent, "oracle_notes", None) or "").strip()
    if _DATIVE_RING_FALLBACK_NOTE in notes:
        return
    ent.oracle_notes = (
        f"{notes}; {_DATIVE_RING_FALLBACK_NOTE}" if notes else _DATIVE_RING_FALLBACK_NOTE
    )


def _clear_dative_ring_fallback(ent: Any) -> None:
    """Remove the dative ring-syntax fallback marker while preserving other notes."""
    notes = getattr(ent, "oracle_notes", None)
    if not notes:
        return
    parts = [part.strip() for part in str(notes).split("; ") if part.strip()]
    remaining = [part for part in parts if part != _DATIVE_RING_FALLBACK_NOTE]
    ent.oracle_notes = "; ".join(remaining) if remaining else None


def _has_dative_ring_fallback_note(ent: Any) -> bool:
    return _DATIVE_RING_FALLBACK_NOTE in (getattr(ent, "oracle_notes", None) or "")


def _sync_dative_ring_fallback_state(
    ent: Any,
    indices: set[int],
    idx: int,
    used_dative_fallback: bool,
) -> None:
    if used_dative_fallback:
        indices.add(idx)
        _mark_dative_ring_fallback(ent)
    else:
        indices.discard(idx)
        _clear_dative_ring_fallback(ent)


def _restore_dative_ring_fallback_marks(
    entities: list[Any],
    indices: set[int],
) -> None:
    for idx in indices:
        if 0 <= idx < len(entities):
            _mark_dative_ring_fallback(entities[idx])


def _summarize_rdkit_error_log(messages: list[str]) -> str:
    """Return the most useful RDKit parse/sanitize line without stderr noise."""
    useful: list[str] = []
    for raw in messages:
        line = re.sub(r"^\[\d{2}:\d{2}:\d{2}\]\s*", "", str(raw or "")).strip()
        if (
            not line
            or line.startswith("~")
            or "check for mistakes" in line
            or "Failed parsing SMILES" in line
        ):
            continue
        if line not in useful:
            useful.append(line)
        if len(useful) >= 2:
            break
    return "; ".join(useful)


def _diagnose_rdkit_parse_failure(smiles: str) -> str:
    """Produce a concrete RDKit failure reason without changing global log settings."""
    if "???" in smiles:
        return "invalid or truncated token '???' in SMILES"
    if "..." in smiles:
        return "invalid non-covalent/ellipsis token '...' in SMILES"

    try:
        from rdkit import Chem, rdBase
    except Exception as exc:
        return str(exc)

    captured: list[str] = []
    capture_cls = getattr(rdBase, "CaptureErrorLog", None)
    try:
        with _RDKIT_CAPTURE_LOCK:
            if capture_cls is not None:
                with capture_cls() as capture:
                    raw = Chem.MolFromSmiles(smiles, sanitize=False)
                captured_messages = getattr(capture, "messages", []) or []
            else:
                raw = Chem.MolFromSmiles(smiles, sanitize=False)
                captured_messages = []
            if isinstance(captured_messages, str):
                captured = captured_messages.splitlines()
            else:
                captured = [str(message) for message in captured_messages]

            if raw is None:
                summary = _summarize_rdkit_error_log(captured)
                return summary or f"SMILES parse error: {smiles}"

            try:
                Chem.SanitizeMol(raw)
            except Exception as exc:
                return str(exc).strip() or f"RDKit sanitization failed: {smiles}"
    except Exception as exc:
        return str(exc)

    return "RDKit could not validate SMILES under the active chemistry profile"


def _validate_and_canonicalize_impl(
    smiles: str,
    *,
    allow_coordination_complexes: bool = False,
) -> tuple[bool, str, Optional[str], bool]:
    """Internal validator returning whether dative ring-syntax fallback was used."""
    if not smiles or not smiles.strip():
        return False, smiles, "Empty SMILES string", False

    clean_smiles = _normalize_dummy_atom_charge_syntax(smiles.strip())
    try:
        from rdkit import Chem, rdBase

        # Suppress RDKit C++ stderr spam once per process
        _ensure_rdkit_logs_disabled(rdBase)

        with _RDKIT_CAPTURE_LOCK:
            mol, parse_error = _parse_oracle_mol_with_error(
                clean_smiles,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            used_dative_fallback = False
            if mol is None and allow_coordination_complexes:
                normalized = _normalize_coordination_dative_ring_syntax(clean_smiles)
                if normalized != clean_smiles:
                    normalized_mol, normalized_error = _parse_oracle_mol_with_error(
                        normalized,
                        allow_coordination_complexes=True,
                    )
                    if normalized_mol is not None:
                        mol = normalized_mol
                        used_dative_fallback = True
                    elif _has_specific_parse_error(normalized_error):
                        parse_error = normalized_error
            if mol is None:
                if _has_specific_parse_error(parse_error):
                    reason = str(parse_error).strip()
                else:
                    reason = _diagnose_rdkit_parse_failure(clean_smiles)
                return False, clean_smiles, f"RDKit parse failed: {reason}", False

            canonical = Chem.MolToSmiles(mol)
            return True, canonical, None, used_dative_fallback
    except Exception as exc:
        return False, clean_smiles, str(exc), False


def validate_and_canonicalize(
    smiles: str,
    *,
    allow_coordination_complexes: bool = False,
) -> tuple[bool, str, Optional[str]]:
    """Validate SMILES string using RDKit and return canonicalized representation.

    Returns:
        (is_valid, canonical_smiles_or_original, error_message_if_any)
    """
    valid, canonical, error, _used_fallback = _validate_and_canonicalize_impl(
        smiles,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    return valid, canonical, error


def _candidate_violations(
    canonical_smiles: str,
    finding: Optional[OracleFinding],
    *,
    attachment_points: Optional[list[Any]] = None,
    allow_coordination_complexes: bool = False,
) -> list[str]:
    if finding is None:
        return []

    return substructure_violations(
        _parse_oracle_mol(
            canonical_smiles,
            allow_coordination_complexes=allow_coordination_complexes,
        ),
        finding,
        attachment_points=attachment_points,
        allow_coordination_complexes=allow_coordination_complexes,
    )


def _attachment_points_signature(aps: Optional[list[Any]]) -> list[tuple[str, str, str]]:
    """Normalized structural signature for attachment_points change detection."""
    sig: list[tuple[str, str, str]] = []
    for ap in aps or []:
        ph = str(getattr(ap, "placeholder", "") or "").strip()
        var = str(getattr(ap, "variable", "") or "").strip()
        atype = str(getattr(ap, "attachment_type", "atom") or "atom").strip()
        sig.append((ph, var, atype))
    return sig


def _reappend_notes(entities: list[ChemicalEntity], notes_by_idx: dict[int, list[str]]) -> None:
    """Re-attach diagnostic notes after a full oracle re-verify (which rewrites oracle_notes)."""
    for idx, notes in notes_by_idx.items():
        ent = entities[idx]
        suffix = "; ".join(notes)
        ent.oracle_notes = f"{ent.oracle_notes}; {suffix}" if ent.oracle_notes else suffix


def _has_prose_flags(finding: Optional[OracleFinding]) -> bool:
    """True when an OracleFinding carries prose-derived constraints or expectations."""
    if finding is None:
        return False
    return bool(
        _finding_expected_formulas(finding)
        or finding.expected_smiles
        or finding.expected_inchi_key
        or finding.expected_substructure_smiles
        or getattr(finding, "expected_member_smiles", None)
    )


def _resolve_molecule_stage_cfg(config: Any) -> Any:
    """Safely fetch StageModelConfig for parse_visuals/molecule if available."""
    if config is None:
        return None
    gemini_cfg = getattr(config, "gemini", None)
    if gemini_cfg is not None and callable(getattr(gemini_cfg, "get_stage_config", None)):
        try:
            return gemini_cfg.get_stage_config("parse_visuals", sub_stage="molecule")
        except Exception:
            return None
    if callable(getattr(config, "get_stage_config", None)):
        try:
            return config.get_stage_config("parse_visuals", sub_stage="molecule")
        except Exception:
            return None
    return None


def _resolve_mol_validation_cfg(config: Any) -> Any:
    """Resolve MoleculeValidationConfig from GeminiConfig / SchemaConfig / StageConfig."""
    if config is None:
        return None
    gemini_cfg = getattr(config, "gemini", None)
    mol_cfg = getattr(gemini_cfg, "molecules", None) if gemini_cfg is not None else None
    if mol_cfg is not None:
        return mol_cfg
    direct_mol = getattr(config, "molecules", None)
    if direct_mol is not None:
        return direct_mol
    stage_cfg = _resolve_molecule_stage_cfg(config)
    return getattr(stage_cfg, "validation", None) if stage_cfg is not None else None


def _call_chembl_detailed(
    mol: Any,
    *,
    severity_threshold: int,
    exempt_macrocycles: bool,
    exempt_carbenes: bool,
    allow_coordination_complexes: bool = False,
) -> list[tuple[int, str]]:
    if (
        severity_threshold == 5
        and not exempt_macrocycles
        and not exempt_carbenes
        and not allow_coordination_complexes
    ):
        return check_chembl_structure_detailed(mol)
    try:
        return check_chembl_structure_detailed(
            mol,
            severity_threshold=severity_threshold,
            exempt_macrocycles=exempt_macrocycles,
            exempt_carbenes=exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    except TypeError:
        try:
            return check_chembl_structure_detailed(
                mol,
                severity_threshold=severity_threshold,
                exempt_macrocycles=exempt_macrocycles,
                exempt_carbenes=exempt_carbenes,
            )
        except TypeError:
            return check_chembl_structure_detailed(mol)


def _call_chembl_simple(
    mol: Any,
    *,
    severity_threshold: int,
    exempt_macrocycles: bool,
    exempt_carbenes: bool,
    allow_coordination_complexes: bool = False,
) -> list[str]:
    if (
        severity_threshold == 5
        and not exempt_macrocycles
        and not exempt_carbenes
        and not allow_coordination_complexes
    ):
        return check_chembl_structure(mol)
    try:
        return check_chembl_structure(
            mol,
            severity_threshold=severity_threshold,
            exempt_macrocycles=exempt_macrocycles,
            exempt_carbenes=exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    except TypeError:
        try:
            return check_chembl_structure(
                mol,
                severity_threshold=severity_threshold,
                exempt_macrocycles=exempt_macrocycles,
                exempt_carbenes=exempt_carbenes,
            )
        except TypeError:
            return check_chembl_structure(mol)


def _call_verify_oracle(
    entities: list[Any],
    *,
    context: str,
    full_doc_text: str = "",
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
) -> list[OracleFinding]:
    extra: dict[str, Any] = {"full_doc_text": full_doc_text} if full_doc_text else {}
    if (
        enable_chembl
        and chembl_severity_threshold == 5
        and not chembl_exempt_macrocycles
        and not chembl_exempt_carbenes
        and not allow_coordination_complexes
    ):
        return verify_entities_with_oracle(entities, context=context, **extra)
    try:
        return verify_entities_with_oracle(
            entities,
            context=context,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            **extra,
        )
    except TypeError:
        return verify_entities_with_oracle(entities, context=context)


def _has_long_aliphatic_chain(mol: Any, min_carbons: int = 6) -> bool:
    """Return True if mol has an acyclic non-aromatic carbon chain of >= min_carbons."""
    if mol is None or min_carbons < 2:
        return False
    adj: dict[int, list[int]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 6 and not atom.IsInRing() and not atom.GetIsAromatic():
            idx = atom.GetIdx()
            neighbors = [
                nbr.GetIdx()
                for nbr in atom.GetNeighbors()
                if nbr.GetAtomicNum() == 6 and not nbr.IsInRing() and not nbr.GetIsAromatic()
            ]
            adj[idx] = neighbors
    if len(adj) < min_carbons:
        return False

    best = 0

    def _dfs(node: int, visited: set[int], length: int) -> None:
        nonlocal best
        if length > best:
            best = length
        if best >= min_carbons:
            return
        for nxt in adj.get(node, []):
            if nxt not in visited:
                visited.add(nxt)
                _dfs(nxt, visited, length + 1)
                visited.remove(nxt)
                if best >= min_carbons:
                    return

    for start in adj:
        _dfs(start, {start}, 1)
        if best >= min_carbons:
            return True
    return best >= min_carbons


def _is_roundtrip_risky_molecule(
    smiles: str,
    *,
    min_chain_carbons: int = 6,
    min_heavy_atoms: int = 35,
    allow_coordination_complexes: bool = False,
) -> bool:
    """Return True if SMILES is complex/ambiguous enough to justify visual round-trip check."""
    if not smiles or _is_markush_smiles(smiles):
        return False
    mol = _parse_oracle_mol(smiles, allow_coordination_complexes=allow_coordination_complexes)
    if mol is None:
        return False
    if allow_coordination_complexes and _has_coordination_metal_atom(mol):
        # Compact coordination complexes are OCSR-sensitive even when they fall below the
        # organic-molecule thresholds. Require a non-trivial organic ligand (>= 2 carbons)
        # and enough heavy atoms so simple inorganic oxo anions / alkali salts are skipped.
        carbon_count = sum(1 for atom in mol.GetAtoms() if atom.GetAtomicNum() == 6)
        if carbon_count >= 2 and mol.GetNumHeavyAtoms() >= 8:
            return True
    if mol.GetNumHeavyAtoms() >= min_heavy_atoms:
        return True
    if _has_long_aliphatic_chain(mol, min_carbons=min_chain_carbons):
        return True
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings() if ring_info is not None else ()
    if any(len(r) >= 12 for r in atom_rings):
        return True
    if len(atom_rings) >= 3:
        return True
    if ring_info is not None:
        for bond in mol.GetBonds():
            if ring_info.NumBondRings(bond.GetIdx()) > 1 and len(atom_rings) >= 2:
                # Bridged/fused bicyclic+ core where >=3 ring atoms overlap can be risky
                b_rings = [
                    r
                    for r in atom_rings
                    if bond.GetBeginAtomIdx() in r and bond.GetEndAtomIdx() in r
                ]
                if len(b_rings) >= 2 and any(
                    len(set(b_rings[0]) & set(r2)) >= 3 for r2 in b_rings[1:]
                ):
                    return True
    return False


def _render_smiles_to_pil(
    smiles: str,
    size: tuple[int, int] = (1000, 1000),
    *,
    allow_coordination_complexes: bool = False,
) -> Optional[Any]:
    """Render a SMILES string into an in-memory PIL Image for ViCoR comparison.

    Uses the Cairo vector drawer at high resolution with CoordGen layout when available,
    an opaque white background, and explicit hydrogens on donor heteroatoms. Falls back
    to RDKit's legacy ``Draw.MolToImage`` if Cairo drawing fails on a non-standard graph.
    """
    mol = _parse_oracle_mol(smiles, allow_coordination_complexes=allow_coordination_complexes)
    if mol is None:
        return None
    try:
        width, height = int(size[0]), int(size[1])
    except Exception:
        width, height = 1000, 1000
    width = max(width, 1)
    height = max(height, 1)

    try:
        from io import BytesIO

        from PIL import Image

        png_bytes: Optional[bytes] = None
        legacy_image: Optional[Any] = None
        svg_bytes: Optional[bytes] = None

        with _RDKIT_CAPTURE_LOCK:
            from rdkit import Chem

            render_mol = Chem.Mol(mol)
            # Explicitly draw hydrogens on donor heteroatoms (N, O, P, S, Se) so NH/OH/SH
            # donors are visible in the comparison render; carbon hydrogens stay implicit.
            try:
                donor_idxs = [
                    atom.GetIdx()
                    for atom in render_mol.GetAtoms()
                    if atom.GetAtomicNum() in (7, 8, 15, 16, 34)
                    and atom.GetTotalNumHs() > 0
                ]
                if donor_idxs:
                    render_mol = Chem.AddHs(render_mol, onlyOnAtoms=donor_idxs, addCoords=False)
            except Exception:
                pass

            try:
                from rdkit.Chem import rdCoordGen

                rdCoordGen.AddCoords(render_mol)
            except Exception:
                try:
                    from rdkit.Chem import rdDepictor

                    rdDepictor.Compute2DCoords(render_mol)
                except Exception:
                    pass

            try:
                from rdkit.Chem.Draw import rdMolDraw2D

                drawer = rdMolDraw2D.MolDraw2DCairo(width, height)
                opts = drawer.drawOptions()
                try:
                    opts.backgroundColour = (1.0, 1.0, 1.0, 1.0)
                    opts.clearBackground = True
                except Exception:
                    pass
                opts.includeRadicals = True
                try:
                    opts.useDefaultAtomPalette()
                except Exception:
                    pass
                try:
                    opts.minFontSize = max(int(getattr(opts, "minFontSize", 6)), 12)
                    opts.maxFontSize = max(int(getattr(opts, "maxFontSize", 40)), 48)
                except Exception:
                    pass

                drawer.DrawMolecule(render_mol)
                drawer.FinishDrawing()
                png_bytes = drawer.GetDrawingText()
            except Exception as cairo_exc:
                logger.debug(
                    f"Cairo render failed for SMILES '{smiles}' ({cairo_exc}); falling back to "
                    "Draw.MolToImage/SVG rasterization."
                )
                try:
                    from rdkit.Chem import Draw

                    legacy_image = Draw.MolToImage(render_mol, size=(width, height))
                except Exception as legacy_exc:
                    logger.debug(
                        f"Draw.MolToImage fallback failed for '{smiles}': {legacy_exc}"
                    )
                    try:
                        from rdkit.Chem.Draw import rdMolDraw2D

                        svg_drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
                        svg_opts = svg_drawer.drawOptions()
                        try:
                            svg_opts.backgroundColour = (1.0, 1.0, 1.0, 1.0)
                            svg_opts.clearBackground = True
                        except Exception:
                            pass
                        svg_drawer.DrawMolecule(render_mol)
                        svg_drawer.FinishDrawing()
                        svg_bytes = svg_drawer.GetDrawingText().encode("utf-8")
                    except Exception as svg_exc:
                        logger.debug(
                            f"SVG fallback failed for SMILES '{smiles}': {svg_exc}"
                        )
                        return None

        if legacy_image is not None:
            return legacy_image
        if png_bytes is None:
            if svg_bytes is None:
                return None
            try:
                import pymupdf as fitz

                with FITZ_LOCK:
                    svg_doc = fitz.open(stream=svg_bytes, filetype="svg")
                    try:
                        pix = svg_doc[0].get_pixmap(alpha=False)
                        png_bytes = pix.tobytes("png")
                    finally:
                        svg_doc.close()
            except Exception as svg_exc:
                logger.debug(f"SVG fallback failed for SMILES '{smiles}': {svg_exc}")
                return None
        img = Image.open(BytesIO(png_bytes))
        img.load()
        return img.convert("RGB")
    except Exception as exc:
        logger.debug(f"Could not render SMILES '{smiles}' to PIL image: {exc}")
        return None


def _append_oracle_note(ent: Any, note: str) -> None:
    ent.oracle_notes = f"{ent.oracle_notes}; {note}" if ent.oracle_notes else note


def _smiles_text_has_metal(smiles: str) -> bool:
    """Fallback metal detection for syntactically unparseable SMILES text."""
    from rdkit import Chem, rdBase

    _ensure_rdkit_logs_disabled(rdBase)
    with _RDKIT_CAPTURE_LOCK:
        table = Chem.GetPeriodicTable()
        for symbol in re.findall(r"\[(?:\d+m?)?([A-Z][a-z]?)", smiles):
            try:
                atomic_num = table.GetAtomicNumber(symbol)
            except Exception:
                continue
            if atomic_num > 0 and atomic_num not in _NON_METAL_ATOMIC_NUMS:
                return True
        return False


def _drops_metal_center(
    old_smiles: str,
    new_can: str,
    *,
    allow_coordination_complexes: bool,
) -> bool:
    """Return True if a candidate replaces a metal-containing SMILES with metal-free SMILES."""
    if not allow_coordination_complexes:
        return False
    old_mol = _parse_oracle_mol(old_smiles, allow_coordination_complexes=True)
    if old_mol is None:
        from rdkit import Chem

        with _RDKIT_CAPTURE_LOCK:
            old_mol = Chem.MolFromSmiles(old_smiles, sanitize=False)
    new_mol = _parse_oracle_mol(new_can, allow_coordination_complexes=True)
    if new_mol is None:
        from rdkit import Chem

        with _RDKIT_CAPTURE_LOCK:
            new_mol = Chem.MolFromSmiles(new_can, sanitize=False)
    old_has_metal = (
        _has_metal_atom(old_mol)
        if old_mol is not None
        else _smiles_text_has_metal(old_smiles)
    )
    return (
        new_mol is not None
        and old_has_metal
        and not _has_metal_atom(new_mol)
        and not any(atom.GetAtomicNum() == 0 for atom in new_mol.GetAtoms())
    )


def _evaluate_roundtrip_candidate(
    ent: ChemicalEntity,
    cand_smi: str,
    disc: str,
    *,
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
    finding: Optional[OracleFinding],
) -> tuple[str, str, str, bool]:
    """Apply the shared ViCoR acceptance gates to a candidate SMILES.

    Returns ``(outcome, canonical_or_candidate, note, used_dative_fallback)`` where
    ``outcome`` is one of ``accepted``, ``invalid``, ``noop``, ``metal_loss``,
    ``chembl`` or ``prose``. Does not mutate the entity; callers apply the fallback
    marker only when the candidate is accepted.
    """
    valid, new_can, validation_err, used_dative_fallback = _validate_and_canonicalize_impl(
        cand_smi, allow_coordination_complexes=allow_coordination_complexes
    )
    if not valid or _is_markush_smiles(new_can):
        detail = validation_err or "invalid SMILES"
        return (
            "invalid",
            cand_smi,
            f"visual_roundtrip_rejected_invalid: {cand_smi} ({disc}); RDKit: {detail}",
            used_dative_fallback,
        )
    if new_can == ent.smiles:
        return "noop", new_can, f"visual_roundtrip_mismatch: {disc}", used_dative_fallback

    if _drops_metal_center(
        ent.smiles,
        new_can,
        allow_coordination_complexes=allow_coordination_complexes,
    ):
        # Deterministic guard: ViCoR must not silently replace a coordination
        # complex with a metal-free organic fragment.
        return (
            "metal_loss",
            new_can,
            f"visual_roundtrip_rejected_metal_loss: {new_can}",
            used_dative_fallback,
        )

    if enable_chembl:
        old_mol = _parse_oracle_mol(
            ent.smiles, allow_coordination_complexes=allow_coordination_complexes
        )
        new_mol = _parse_oracle_mol(
            new_can, allow_coordination_complexes=allow_coordination_complexes
        )
        if old_mol is not None and new_mol is not None:
            old_issues = _call_chembl_detailed(
                old_mol,
                severity_threshold=chembl_severity_threshold,
                exempt_macrocycles=chembl_exempt_macrocycles,
                exempt_carbenes=chembl_exempt_carbenes,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            new_issues = _call_chembl_detailed(
                new_mol,
                severity_threshold=chembl_severity_threshold,
                exempt_macrocycles=chembl_exempt_macrocycles,
                exempt_carbenes=chembl_exempt_carbenes,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            old_max = max((sev for sev, _ in old_issues), default=0)
            new_max = max((sev for sev, _ in new_issues), default=0)
            if len(new_issues) > len(old_issues) or new_max > old_max:
                return (
                    "chembl",
                    new_can,
                    f"visual_roundtrip_rejected_chembl: {new_can}",
                    used_dative_fallback,
                )

    if finding is not None:
        violations = _candidate_violations(
            new_can,
            finding,
            attachment_points=list(getattr(ent, "attachment_points", None) or []),
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if violations:
            return (
                "prose",
                new_can,
                f"visual_roundtrip_rejected_prose: {new_can} ({'; '.join(violations)})",
                used_dative_fallback,
            )

    return "accepted", new_can, "", used_dative_fallback


def _apply_roundtrip_acceptance(
    ent: ChemicalEntity,
    new_can: str,
    disc: str,
    replacements: dict[str, str],
    *,
    idx: int,
    findings: Optional[list[OracleFinding]],
    note_prefix: str,
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
    used_dative_fallback: bool = False,
) -> None:
    """Commit an accepted ViCoR candidate, keeping oracle findings in sync."""
    old_smiles = ent.smiles
    replacements[old_smiles] = new_can
    ent.smiles = new_can
    ent.smiles_valid = True
    ent.rdkit_error = None
    ent.provenance_status = "unverified_valid"
    finding = findings[idx] if findings is not None and idx < len(findings) else None
    if findings is not None and finding is not None:
        findings[idx] = _call_reverify_oracle(
            ent,
            finding,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    if used_dative_fallback:
        _mark_dative_ring_fallback(ent)
    else:
        _clear_dative_ring_fallback(ent)
    _append_oracle_note(ent, f"{note_prefix} ({disc})")


def _run_visual_roundtrip_syntax_retry(
    client: Any,
    candidates: list[tuple[str, str, str, str]],
    *,
    gen_kwargs: dict[str, Any],
    allow_coordination_complexes: bool,
) -> list[Optional[str]]:
    """Make one batched lightweight text-only syntax repair attempt for rejected candidates."""
    if not candidates:
        return []

    desc_lines: list[str] = []
    for prompt_label, _, cand_smi, diagnostic in candidates:
        desc_lines.append(
            f"- Label '{prompt_label}': candidate SMILES `{cand_smi}`; "
            f"RDKit validation error: {diagnostic}"
        )
    prompt = (
        "SMILES Syntax Micro-Repair:\n"
        "Proposed corrected SMILES below were rejected by RDKit. For each label, fix ONLY "
        "its SMILES syntax, valence, or invalid duplicate ring-closure edge so it parses "
        "cleanly. Preserve the intended atom connectivity and all valid fragments; do not "
        "redesign the molecule.\n"
        + "\n".join(desc_lines)
        + (
            "\nReturn JSON with `corrections`: one item per label providing `label` and "
            "`corrected_smiles`."
        )
    )
    retry_kwargs = dict(gen_kwargs)
    retry_kwargs.pop("media_resolution", None)
    if retry_kwargs.get("thinking_budget") is None:
        retry_kwargs["thinking_level"] = "low"
    current_tokens = retry_kwargs.get("max_output_tokens")
    retry_kwargs["max_output_tokens"] = (
        min(int(current_tokens), 8192) if current_tokens is not None else 8192
    )
    retry_kwargs["response_schema"] = SmilesCorrectionResponse
    retry_kwargs["stage_name"] = "visual_roundtrip_syntax_repair"
    if allow_coordination_complexes:
        retry_kwargs["system_instruction"] = _read_rdkit_coordination_fragment()
    else:
        retry_kwargs.pop("system_instruction", None)
    try:
        retry_res: SmilesCorrectionResponse = client.generate_structured(
            [prompt], **retry_kwargs
        )
    except Exception as exc:
        logger.warning(f"Visual round-trip syntax micro-repair failed: {exc}")
        return [None] * len(candidates)

    corrections_by_label: dict[str, deque[SmilesCorrectionItem]] = {}
    for item in getattr(retry_res, "corrections", []) or []:
        lbl = (getattr(item, "label", None) or "").strip().lower()
        if lbl:
            corrections_by_label.setdefault(lbl, deque()).append(item)

    results: list[Optional[str]] = []
    for prompt_label, fallback_label, _, _ in candidates:
        exact_key = (prompt_label or "").strip().lower()
        fallback_key = (fallback_label or "").strip().lower()
        item: Optional[SmilesCorrectionItem] = None
        if exact_key in corrections_by_label and corrections_by_label[exact_key]:
            item = corrections_by_label[exact_key].popleft()
        elif (
            fallback_key
            and fallback_key in corrections_by_label
            and corrections_by_label[fallback_key]
        ):
            item = corrections_by_label[fallback_key].popleft()
        corrected = (
            (getattr(item, "corrected_smiles", None) or "").strip()
            if item is not None
            else ""
        )
        results.append(corrected or None)
    return results


def _run_visual_roundtrip_repair(
    repair_candidates: list[tuple[str, int, ChemicalEntity, str, Any]],
    crop_paths: list[Any],
    client: Any,
    replacements: dict[str, str],
    *,
    gen_kwargs: dict[str, Any],
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
    findings: Optional[list[OracleFinding]],
) -> None:
    """Single batched targeted repair for mismatches without a usable correction."""
    if not repair_candidates:
        return

    desc_lines: list[str] = []
    for i, (prompt_label, _, ent, disc, _) in enumerate(repair_candidates):
        desc_lines.append(
            f"- Label '{prompt_label}': current SMILES `{ent.smiles}`; "
            f"suspected discrepancy: {disc} "
            f"(comparison render image #{i + 1} attached after source crop(s))."
        )
    coordination_change_clause = (
        ", coordination bonds to the metal" if allow_coordination_complexes else ""
    )
    coordination_keep_sentence = (
        " When coordination complexes are allowed, you MUST keep the metal atom "
        "and its coordination sphere."
        if allow_coordination_complexes
        else ""
    )
    prompt = (
        "Visual Round-Trip Targeted Repair (ViCoR follow-up):\n"
        "The initial round-trip comparison flagged the structures below as not matching the "
        "ORIGINAL figure crop(s), but did not provide a usable corrected SMILES.\n"
        "Re-inspect the ORIGINAL figure crop(s) directly. The `suspected_discrepancy` is only "
        "a hypothesis: verify it against the drawing before changing anything.\n"
        "Change ONLY the structural elements (bonds, rings, chain lengths, heteroatoms, "
        "explicit NH/OH hydrogens on donor atoms"
        + coordination_change_clause
        + ") that genuinely contradict the original drawing. Do not break fragments that are "
        "already correct.\n"
        "Return a valid canonical SMILES in `corrected_smiles` for each repaired item, or "
        "null if the structure cannot be reliably repaired."
        + coordination_keep_sentence
        + "\n"
        + "\n".join(desc_lines)
        + (
            "\nReturn JSON with `items`: for each label provide `corrected_smiles` and an "
            "optional brief `discrepancy`."
        )
    )
    contents = list(crop_paths) + [img for _, _, _, _, img in repair_candidates] + [prompt]
    repair_kwargs = dict(gen_kwargs)
    repair_kwargs["stage_name"] = "visual_roundtrip_repair"
    try:
        repair_res: VisualRoundTripResponse = client.generate_structured(
            contents, **repair_kwargs
        )
    except Exception as exc:
        logger.warning(f"Visual round-trip repair failed: {exc}")
        return

    items_by_label: dict[str, deque[VisualRoundTripItem]] = {}
    for it in getattr(repair_res, "items", []) or []:
        lbl = (getattr(it, "label", None) or "").strip().lower()
        if lbl:
            items_by_label.setdefault(lbl, deque()).append(it)

    invalid_candidates: list[tuple[str, int, ChemicalEntity, str, str, str]] = []
    for prompt_label, idx, ent, disc, _ in repair_candidates:
        exact_key = (prompt_label or "").strip().lower()
        fallback_key = (ent.label or "").strip().lower()
        item: Optional[VisualRoundTripItem] = None
        if exact_key in items_by_label and items_by_label[exact_key]:
            item = items_by_label[exact_key].popleft()
        elif fallback_key and fallback_key in items_by_label and items_by_label[fallback_key]:
            item = items_by_label[fallback_key].popleft()
        if item is None:
            continue
        cand_smi = (item.corrected_smiles or "").strip()
        if not cand_smi:
            continue

        finding = findings[idx] if findings is not None and idx < len(findings) else None
        outcome, new_can, note, used_dative_fallback = _evaluate_roundtrip_candidate(
            ent,
            cand_smi,
            disc,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            finding=finding,
        )
        if outcome == "invalid" and allow_coordination_complexes:
            invalid_candidates.append((prompt_label, idx, ent, disc, cand_smi, note))
            continue
        if outcome != "accepted":
            # Keep the original mismatch diagnosis; repair rejections must not replace it.
            logger.info(
                f"Visual round-trip repair for '{ent.label}' rejected ({outcome}): {note}"
            )
            continue

        _apply_roundtrip_acceptance(
            ent,
            new_can,
            disc,
            replacements,
            idx=idx,
            findings=findings,
            note_prefix="visual_roundtrip_repaired",
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            used_dative_fallback=used_dative_fallback,
        )

    if not invalid_candidates:
        return

    retry_results = _run_visual_roundtrip_syntax_retry(
        client,
        [
            (prompt_label, ent.label or "", cand_smi, note)
            for prompt_label, _idx, ent, _disc, cand_smi, note in invalid_candidates
        ],
        gen_kwargs=gen_kwargs,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    for (_prompt_label, idx, ent, disc, _cand_smi, note), retry_smi in zip(
        invalid_candidates, retry_results, strict=True
    ):
        outcome = "invalid"
        new_can = ""
        used_dative_fallback = False
        if retry_smi:
            finding = findings[idx] if findings is not None and idx < len(findings) else None
            outcome, new_can, note, used_dative_fallback = _evaluate_roundtrip_candidate(
                ent,
                retry_smi,
                disc,
                enable_chembl=enable_chembl,
                chembl_severity_threshold=chembl_severity_threshold,
                chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                chembl_exempt_carbenes=chembl_exempt_carbenes,
                allow_coordination_complexes=allow_coordination_complexes,
                finding=finding,
            )
        if outcome != "accepted":
            logger.info(
                f"Visual round-trip repair for '{ent.label}' rejected ({outcome}): {note}"
            )
            continue

        _apply_roundtrip_acceptance(
            ent,
            new_can,
            disc,
            replacements,
            idx=idx,
            findings=findings,
            note_prefix="visual_roundtrip_repaired",
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            used_dative_fallback=used_dative_fallback,
        )



def _run_visual_roundtrip_check(
    entities: list[ChemicalEntity],
    crop_paths: list[Any],
    client: Any,
    replacements: dict[str, str],
    *,
    mode: str,
    min_chain_carbons: int,
    min_heavy_atoms: int,
    resolved_model: Optional[str],
    resolved_temp: Optional[float],
    resolved_tokens: Optional[int],
    resolved_res: Optional[str],
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
    resolved_provider: Optional[str] = None,
    resolved_tlevel: Optional[str] = None,
    resolved_tbudget: Optional[int] = None,
    findings: Optional[list[OracleFinding]] = None,
) -> None:
    """Selective ViCoR visual round-trip check for RDKit-valid unverified structures."""
    if client is None or not crop_paths or mode == "off":
        return

    candidates: list[tuple[int, ChemicalEntity, Any]] = []
    for idx, ent in enumerate(entities):
        if not ent.smiles_valid or _is_markush_smiles(ent.smiles):
            continue
        if getattr(ent, "provenance_status", "unverified_valid") != "unverified_valid":
            continue
        if (
            mode == "unverified_risky"
            and not _is_roundtrip_risky_molecule(
                ent.smiles,
                min_chain_carbons=min_chain_carbons,
                min_heavy_atoms=min_heavy_atoms,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            and not _has_dative_ring_fallback_note(ent)
        ):
            continue
        rendered = _render_smiles_to_pil(
            ent.smiles,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if rendered is not None:
            candidates.append((idx, ent, rendered))

    if not candidates:
        return

    label_counts = Counter((ent.label or "").strip().lower() for _, ent, _ in candidates)
    prompt_labels: list[str] = []
    desc_lines: list[str] = []
    for i, (_, ent, _) in enumerate(candidates):
        raw_label = (ent.label or "").strip()
        norm_label = raw_label.lower()
        if not raw_label:
            prompt_label = f"[#{i + 1}]"
        elif label_counts[norm_label] > 1:
            prompt_label = f"{raw_label} [#{i + 1}]"
        else:
            prompt_label = raw_label
        prompt_labels.append(prompt_label)
        desc_lines.append(
            f"- Label '{prompt_label}': extracted SMILES `{ent.smiles}` "
            f"(comparison render image #{i + 1} attached after source crop)."
        )
    prompt = (
        "Visual Round-Trip Verification (ViCoR):\n"
        "Compare the ORIGINAL figure crop(s) against the RDKit-rendered candidate SMILES image(s) "
        "attached after them.\n"
        "For each candidate below, verify whether atom connectivity, aliphatic chain lengths, ring "
        "sizes, "
        "substituent attachment positions, and heteroatoms match the original drawing.\n"
        + "\n".join(desc_lines)
        + (
            "\nReturn JSON with `items`: for each label set `matches_drawing` (true/false), "
            "optional brief `discrepancy`, and `corrected_smiles` only if `matches_drawing` is "
            "false and you can supply the exact corrected SMILES."
        )
    )
    contents = list(crop_paths) + [img for _, _, img in candidates] + [prompt]
    gen_kwargs: dict[str, Any] = {
        "response_schema": VisualRoundTripResponse,
        "stage_name": "visual_roundtrip_check",
    }
    if resolved_model is not None:
        gen_kwargs["model"] = resolved_model
    if resolved_temp is not None:
        gen_kwargs["temperature"] = resolved_temp
    if resolved_tokens is not None:
        gen_kwargs["max_output_tokens"] = resolved_tokens
    if resolved_res is not None:
        gen_kwargs["media_resolution"] = resolved_res
    if resolved_tlevel is not None:
        gen_kwargs["thinking_level"] = resolved_tlevel
    if resolved_tbudget is not None:
        gen_kwargs["thinking_budget"] = resolved_tbudget
    if resolved_provider is not None:
        gen_kwargs["provider"] = resolved_provider

    try:
        rt_res: VisualRoundTripResponse = client.generate_structured(contents, **gen_kwargs)
    except Exception as exc:
        logger.warning(f"Visual round-trip check failed: {exc}")
        return

    items_by_label: dict[str, deque[VisualRoundTripItem]] = {}
    for it in getattr(rt_res, "items", []) or []:
        lbl = (getattr(it, "label", None) or "").strip().lower()
        if lbl:
            items_by_label.setdefault(lbl, deque()).append(it)

    repair_candidates: list[tuple[str, int, ChemicalEntity, str, Any]] = []
    for cand_pos, (idx, ent, rendered) in enumerate(candidates):
        exact_key = prompt_labels[cand_pos].strip().lower()
        fallback_key = (ent.label or "").strip().lower()
        item: Optional[VisualRoundTripItem] = None
        if exact_key in items_by_label and items_by_label[exact_key]:
            item = items_by_label[exact_key].popleft()
        elif fallback_key and fallback_key in items_by_label and items_by_label[fallback_key]:
            item = items_by_label[fallback_key].popleft()
        if item is None or item.matches_drawing:
            continue
        disc = (item.discrepancy or "drawing discrepancy").strip()
        cand_smi = (item.corrected_smiles or "").strip()
        if not cand_smi:
            _append_oracle_note(ent, f"visual_roundtrip_mismatch: {disc}")
            ent.provenance_status = "mismatch_flagged"
            repair_candidates.append((prompt_labels[cand_pos], idx, ent, disc, rendered))
            continue

        finding = findings[idx] if findings is not None and idx < len(findings) else None
        outcome, new_can, note, used_dative_fallback = _evaluate_roundtrip_candidate(
            ent,
            cand_smi,
            disc,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            finding=finding,
        )
        if outcome == "accepted":
            _apply_roundtrip_acceptance(
                ent,
                new_can,
                disc,
                replacements,
                idx=idx,
                findings=findings,
                note_prefix="visual_roundtrip_corrected",
                enable_chembl=enable_chembl,
                chembl_severity_threshold=chembl_severity_threshold,
                chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                chembl_exempt_carbenes=chembl_exempt_carbenes,
                allow_coordination_complexes=allow_coordination_complexes,
                used_dative_fallback=used_dative_fallback,
            )
            continue

        _append_oracle_note(ent, note)
        ent.provenance_status = "mismatch_flagged"
        if outcome in ("invalid", "noop"):
            # Missing/unparseable/no-op corrections get one targeted repair attempt.
            repair_candidates.append((prompt_labels[cand_pos], idx, ent, disc, rendered))

    _run_visual_roundtrip_repair(
        repair_candidates,
        crop_paths,
        client,
        replacements,
        gen_kwargs=gen_kwargs,
        enable_chembl=enable_chembl,
        chembl_severity_threshold=chembl_severity_threshold,
        chembl_exempt_macrocycles=chembl_exempt_macrocycles,
        chembl_exempt_carbenes=chembl_exempt_carbenes,
        allow_coordination_complexes=allow_coordination_complexes,
        findings=findings,
    )


def _call_reverify_oracle(
    ent: Any,
    finding: OracleFinding,
    *,
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
    allow_coordination_complexes: bool,
) -> OracleFinding:
    if (
        enable_chembl
        and chembl_severity_threshold == 5
        and not chembl_exempt_macrocycles
        and not chembl_exempt_carbenes
        and not allow_coordination_complexes
    ):
        return reverify_entity_with_finding(ent, finding)
    try:
        return reverify_entity_with_finding(
            ent,
            finding,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    except TypeError:
        return reverify_entity_with_finding(ent, finding)


def validate_and_correct_entities(
    entities: list[ChemicalEntity],
    crop_paths: list[Any],
    client: Optional[GeminiClient],
    config: Any,
    stage_model: Optional[str] = None,
    max_attempts: Optional[int] = None,
    stage_name: str = "rdkit_correction",
    context: str = "",
    visual_domain_profile: Any = None,
    full_doc_text: str = "",
) -> tuple[list[ChemicalEntity], dict[str, str]]:
    """Validate entities via RDKit with iterative self-correction retries.

    Returns:
        (updated_entities, smiles_replacements_map)
    """
    mol_cfg = _resolve_mol_validation_cfg(config)
    profile = (
        visual_domain_profile
        if visual_domain_profile is not None
        else getattr(config, "visual_domain_profile", None)
    )
    should_validate = getattr(mol_cfg, "validate_rdkit", True) if mol_cfg else True
    enable_oracle = getattr(mol_cfg, "enable_ocsr_oracle", True) if mol_cfg else True
    enable_chembl = bool(getattr(mol_cfg, "enable_chembl_checks", True)) if mol_cfg else True
    chembl_severity_threshold = (
        int(getattr(mol_cfg, "chembl_severity_threshold", 5)) if mol_cfg else 5
    )
    chembl_exempt_macrocycles = (
        bool(getattr(mol_cfg, "chembl_exempt_macrocycles", False)) if mol_cfg else False
    )
    chembl_exempt_carbenes = (
        bool(getattr(mol_cfg, "chembl_exempt_carbenes", False)) if mol_cfg else False
    )
    allow_coordination_complexes = (
        bool(getattr(profile, "allow_coordination_complexes", False)) if profile else False
    )
    if profile is not None and not getattr(profile, "enable_rdkit", True):
        return entities, {}
    if profile is not None and not getattr(profile, "enable_ocsr", True):
        enable_oracle = False
    if max_attempts is not None:
        max_retries = max_attempts
    elif mol_cfg is not None:
        max_retries = getattr(
            mol_cfg,
            "max_retries",
            getattr(mol_cfg, "max_rdkit_retries", 1),
        )
    else:
        max_retries = 2

    stage_cfg = _resolve_molecule_stage_cfg(config)
    cfg_provider = getattr(stage_cfg, "provider", None) if stage_cfg is not None else None
    resolved_provider = (
        cfg_provider.strip()
        if isinstance(cfg_provider, str) and cfg_provider.strip().lower() not in ("", "gemini")
        else None
    )
    cfg_model = getattr(stage_cfg, "model", None) if stage_cfg is not None else None
    resolved_model = stage_model or (
        cfg_model if isinstance(cfg_model, str) and cfg_model else None
    )
    cfg_temp = getattr(stage_cfg, "temperature", None) if stage_cfg is not None else None
    resolved_temp = (
        float(cfg_temp)
        if isinstance(cfg_temp, (int, float)) and not isinstance(cfg_temp, bool)
        else None
    )
    cfg_tokens = getattr(stage_cfg, "max_output_tokens", None) if stage_cfg is not None else None
    resolved_tokens = (
        cfg_tokens
        if isinstance(cfg_tokens, int) and not isinstance(cfg_tokens, bool)
        else None
    )
    cfg_res = getattr(stage_cfg, "media_resolution", None) if stage_cfg is not None else None
    resolved_res = cfg_res if isinstance(cfg_res, str) and cfg_res else None
    cfg_tlevel = getattr(stage_cfg, "thinking_level", None) if stage_cfg is not None else None
    resolved_tlevel = (
        cfg_tlevel.strip().lower()
        if isinstance(cfg_tlevel, str)
        and cfg_tlevel.strip().lower() in ("minimal", "low", "medium", "high")
        else "medium"
    )
    cfg_tbudget = getattr(stage_cfg, "thinking_budget", None) if stage_cfg is not None else None
    resolved_tbudget = (
        cfg_tbudget
        if isinstance(cfg_tbudget, int) and not isinstance(cfg_tbudget, bool)
        else None
    )

    replacements: dict[str, str] = {}
    if not should_validate or not entities:
        return entities, replacements

    # Initial RDKit validation pass
    dative_fallback_indices: set[int] = set()
    for idx, ent in enumerate(entities):
        orig = ent.smiles
        valid, can, err, used_dative_fallback = _validate_and_canonicalize_impl(
            orig, allow_coordination_complexes=allow_coordination_complexes
        )
        if valid:
            ent.smiles = can
            ent.smiles_valid = True
            ent.rdkit_error = None
            _sync_dative_ring_fallback_state(
                ent, dative_fallback_indices, idx, used_dative_fallback
            )
            if orig != can:
                replacements[orig] = can
        else:
            ent.smiles_valid = False
            ent.rdkit_error = err

    # Initial deterministic OCSR oracle check (ChEMBL, Formula/HRMS, py2opsin IUPAC/substituents)
    findings: Optional[list[OracleFinding]] = None
    if enable_oracle:
        findings = _call_verify_oracle(
            entities,
            context=context,
            full_doc_text=full_doc_text,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if len(findings) != len(entities):
            findings = None
        _restore_dative_ring_fallback_marks(entities, dative_fallback_indices)

    # If client is provided and there are invalid SMILES or oracle mismatches, enter retry loop
    trust_drawing_reasons: dict[int, Optional[str]] = {}
    if client is not None and max_retries > 0:
        noop_indices: set[int] = set()
        for attempt in range(1, max_retries + 1):
            invalid: list[tuple[int, ChemicalEntity, str]] = []
            for idx, e in enumerate(entities):
                if idx in noop_indices:
                    continue
                if not e.smiles_valid:
                    invalid.append((idx, e, e.rdkit_error or "Invalid SMILES"))
                elif (
                    enable_oracle
                    and getattr(e, "provenance_status", "unverified_valid") == "mismatch_flagged"
                ):
                    invalid.append(
                        (idx, e, getattr(e, "oracle_notes", None) or "Semantic oracle mismatch")
                    )
            if not invalid:
                break

            logger.info(
                f"Validation/Oracle found {len(invalid)} flagged SMILES. "
                f"Attempting Gemini self-correction ({attempt}/{max_retries})…",
            )

            invalid_counts = Counter((e.label or "").strip().lower() for _, e, _ in invalid)
            invalid_prompt_labels: dict[int, str] = {}
            items_lines = []
            for pos, (idx, ent, error_note) in enumerate(invalid):
                finding = findings[idx] if findings else None
                raw_label = (ent.label or "").strip()
                norm_label = raw_label.lower()
                if not raw_label:
                    prompt_label = f"[#{pos + 1}]"
                elif invalid_counts[norm_label] > 1:
                    prompt_label = f"{raw_label} [#{pos + 1}]"
                else:
                    prompt_label = raw_label
                invalid_prompt_labels[idx] = prompt_label
                items_lines.append(
                    f"- Label '{prompt_label}': SMILES '{ent.smiles}' "
                    f"(Validation Error: {error_note}){_format_prose_hints(finding)}"
                )
            template = _compose_rdkit_correction_prompt(allow_coordination_complexes)
            static_sys_prompt, user_tpl = _split_rdkit_correction_prompt(template)
            ctx_text = context.strip() if context and context.strip() else "(none)"
            prompt = user_tpl.replace("{invalid_items_list}", "\n".join(items_lines)).replace(
                "{context}", ctx_text
            )

            is_pure_syntax_only = all(not ent.smiles_valid for _, ent, _ in invalid) and not any(
                _has_prose_flags(findings[idx] if findings and idx < len(findings) else None)
                or any(
                    r.startswith("ChEMBL structure issue:")
                    for r in (findings[idx].reasons if findings and idx < len(findings) else [])
                )
                for idx, _, _ in invalid
            )
            attempt_tlevel = (
                "low"
                if is_pure_syntax_only
                and not allow_coordination_complexes
                and resolved_tbudget is None
                and resolved_tlevel in ("medium", "high")
                else resolved_tlevel
            )

            try:
                contents = list(crop_paths) + [prompt]
                gen_kwargs: dict[str, Any] = {
                    "response_schema": SmilesCorrectionResponse,
                    "stage_name": stage_name,
                    "model": resolved_model,
                    "thinking_level": attempt_tlevel,
                }
                if resolved_temp is not None:
                    gen_kwargs["temperature"] = resolved_temp
                if resolved_tokens is not None:
                    gen_kwargs["max_output_tokens"] = resolved_tokens
                if resolved_res is not None:
                    gen_kwargs["media_resolution"] = resolved_res
                if resolved_tbudget is not None:
                    gen_kwargs["thinking_budget"] = resolved_tbudget
                if static_sys_prompt:
                    gen_kwargs["system_instruction"] = static_sys_prompt
                if resolved_provider is not None:
                    gen_kwargs["provider"] = resolved_provider

                corr_res: SmilesCorrectionResponse = client.generate_structured(
                    contents,
                    **gen_kwargs,
                )

                corr_queues: dict[str, deque[SmilesCorrectionItem]] = {}
                for c in corr_res.corrections:
                    lbl = (getattr(c, "label", None) or "").strip().lower()
                    if lbl:
                        corr_queues.setdefault(lbl, deque()).append(c)
                rejection_notes: dict[int, list[str]] = {}
                changed_indices: set[int] = set()
                flagged_improvements: set[int] = set()
                markush_to_concrete_indices: set[int] = set()

                for idx, ent, _ in invalid:
                    exact_label = (
                        invalid_prompt_labels.get(idx, ent.label) or ""
                    ).strip().lower()
                    norm_label = (ent.label or "").strip().lower()
                    if exact_label in corr_queues and corr_queues[exact_label]:
                        corr_item = corr_queues[exact_label].popleft()
                    elif norm_label and norm_label in corr_queues and corr_queues[norm_label]:
                        corr_item = corr_queues[norm_label].popleft()
                    else:
                        continue
                    old_smiles = ent.smiles
                    corrected_smiles = corr_item.corrected_smiles
                    if corr_item.trust_drawing:
                        reason = (corr_item.prose_conflict_reason or "").strip() or None
                        trust_drawing_reasons[idx] = reason
                    else:
                        trust_drawing_reasons.pop(idx, None)

                    valid, can, err, used_dative_fallback = _validate_and_canonicalize_impl(
                        corrected_smiles,
                        allow_coordination_complexes=allow_coordination_complexes,
                    )
                    if not valid:
                        if ent.smiles_valid:
                            rejection_notes.setdefault(idx, []).append(
                                f"invalid candidate '{corrected_smiles}' rejected ({err}); kept "
                                "previous valid SMILES"
                            )
                            logger.info(
                                f"Invalid correction for '{ent.label}' rejected to preserve valid "
                                f"SMILES: {err}"
                            )
                            continue
                        ent.smiles = corrected_smiles
                        ent.smiles_valid = False
                        ent.rdkit_error = err
                        if corr_item.attachment_points is not None:
                            ent.attachment_points = list(corr_item.attachment_points)
                        if old_smiles != corrected_smiles:
                            replacements[old_smiles] = corrected_smiles
                            changed_indices.add(idx)
                        continue

                    if ent.smiles_valid and can == old_smiles:
                        old_ap_sig = _attachment_points_signature(
                            getattr(ent, "attachment_points", None)
                        )
                        new_ap_sig = (
                            _attachment_points_signature(corr_item.attachment_points)
                            if corr_item.attachment_points is not None
                            else old_ap_sig
                        )
                        ap_changed = (
                            corr_item.attachment_points is not None
                            and new_ap_sig != old_ap_sig
                        )
                        if corr_item.trust_drawing:
                            reason = trust_drawing_reasons.get(idx)
                            rejection_notes.setdefault(idx, []).append(
                                f"VLM trusted drawing over prose ({reason})"
                                if reason
                                else "VLM trusted drawing over prose"
                            )
                        if ap_changed and corr_item.attachment_points is not None:
                            ent.attachment_points = list(corr_item.attachment_points)
                            changed_indices.add(idx)
                        else:
                            noop_indices.add(idx)
                        continue

                    if _drops_metal_center(
                        old_smiles,
                        can,
                        allow_coordination_complexes=allow_coordination_complexes,
                    ):
                        rejection_notes.setdefault(idx, []).append(
                            f"candidate '{can}' rejected: metal_loss (metal centre dropped "
                            "from coordination complex)"
                        )
                        logger.info(
                            f"Correction for '{ent.label}' rejected by metal-loss gate"
                        )
                        continue

                    finding = findings[idx] if findings else None
                    if ent.smiles_valid and finding is not None:
                        is_chembl_only = bool(
                            finding.reasons
                            and all(
                                r.startswith("ChEMBL structure issue:") for r in finding.reasons
                            )
                        )
                        if is_chembl_only and enable_chembl:
                            old_mol = _parse_oracle_mol(
                                old_smiles,
                                allow_coordination_complexes=allow_coordination_complexes,
                            )
                            new_mol = _parse_oracle_mol(
                                can,
                                allow_coordination_complexes=allow_coordination_complexes,
                            )
                            if old_mol is not None and new_mol is not None:
                                old_issues = _call_chembl_detailed(
                                    old_mol,
                                    severity_threshold=chembl_severity_threshold,
                                    exempt_macrocycles=chembl_exempt_macrocycles,
                                    exempt_carbenes=chembl_exempt_carbenes,
                                    allow_coordination_complexes=allow_coordination_complexes,
                                )
                                new_issues = _call_chembl_detailed(
                                    new_mol,
                                    severity_threshold=chembl_severity_threshold,
                                    exempt_macrocycles=chembl_exempt_macrocycles,
                                    exempt_carbenes=chembl_exempt_carbenes,
                                    allow_coordination_complexes=allow_coordination_complexes,
                                )
                                old_max = max((sev for sev, _ in old_issues), default=0)
                                new_max = max((sev for sev, _ in new_issues), default=0)
                                if len(new_issues) > len(old_issues) or new_max > old_max:
                                    rejection_notes.setdefault(idx, []).append(
                                        f"candidate '{can}' rejected: ChEMBL issues worsened "
                                        f"(count {len(old_issues)}->{len(new_issues)}, max "
                                        f"severity {old_max}->{new_max})"
                                    )
                                    logger.info(
                                        f"Correction for '{ent.label}' rejected by ChEMBL "
                                        "regression gate: "
                                        f"count {len(old_issues)}->{len(new_issues)}, max_sev "
                                        f"{old_max}->{new_max}"
                                    )
                                    continue

                    cand_attachment_points = (
                        list(corr_item.attachment_points)
                        if corr_item.attachment_points is not None
                        else list(getattr(ent, "attachment_points", None) or [])
                    )
                    violations = _candidate_violations(
                        can,
                        finding,
                        attachment_points=cand_attachment_points,
                        allow_coordination_complexes=allow_coordination_complexes,
                    )
                    if violations:
                        if corr_item.trust_drawing or not ent.smiles_valid:
                            # Accept RDKit-valid candidate when VLM trusts drawing over prose
                            # or as an improvement over unparseable SMILES, keeping
                            # mismatch_flagged.
                            ent.smiles = can
                            ent.smiles_valid = True
                            ent.rdkit_error = None
                            ent.provenance_status = "mismatch_flagged"
                            _sync_dative_ring_fallback_state(
                                ent, dative_fallback_indices, idx, used_dative_fallback
                            )
                            if corr_item.attachment_points is not None:
                                ent.attachment_points = list(corr_item.attachment_points)
                            if _is_markush_smiles(old_smiles) and not _is_markush_smiles(can):
                                markush_to_concrete_indices.add(idx)
                            replacements[old_smiles] = can
                            changed_indices.add(idx)
                            flagged_improvements.add(idx)
                            if corr_item.trust_drawing:
                                noop_indices.add(idx)
                                reason = trust_drawing_reasons.get(idx)
                                note = (
                                    f"accepted drawing correction '{can}' over prose ({reason})"
                                    if reason
                                    else f"accepted drawing correction '{can}' over prose"
                                )
                                rejection_notes.setdefault(idx, []).append(note)
                                logger.info(
                                    f"Accepted drawing correction for '{ent.label}' with trust_"
                                    f"drawing=True despite prose violations: {violations}"
                                )
                            else:
                                rejection_notes.setdefault(idx, []).append(
                                    f"accepted RDKit-valid candidate '{can}' over invalid SMILES "
                                    f"despite prose violations: {'; '.join(violations)}"
                                )
                                logger.info(
                                    f"Accepted RDKit-valid improvement for '{ent.label}' despite "
                                    f"prose violations: {violations}"
                                )
                            continue
                        rejection_notes.setdefault(idx, []).append(
                            f"candidate '{can}' rejected: {'; '.join(violations)}"
                        )
                        logger.info(
                            f"Correction for '{ent.label}' rejected by prose gate: {violations}"
                        )
                        continue

                    ent.smiles = can
                    ent.smiles_valid = True
                    ent.rdkit_error = None
                    _sync_dative_ring_fallback_state(
                        ent, dative_fallback_indices, idx, used_dative_fallback
                    )
                    if corr_item.attachment_points is not None:
                        ent.attachment_points = list(corr_item.attachment_points)
                    if _is_markush_smiles(old_smiles) and not _is_markush_smiles(can):
                        markush_to_concrete_indices.add(idx)
                    replacements[old_smiles] = can
                    changed_indices.add(idx)

                if enable_oracle and changed_indices:
                    if findings and len(findings) == len(entities):
                        if markush_to_concrete_indices:
                            probe_entities = [
                                entities[i]
                                if i in markush_to_concrete_indices
                                else SimpleNamespace(
                                    label=entities[i].label,
                                    smiles=entities[i].smiles,
                                    smiles_valid=entities[i].smiles_valid,
                                    rdkit_error=getattr(entities[i], "rdkit_error", None),
                                )
                                for i in range(len(entities))
                            ]
                            fresh_findings = _call_verify_oracle(
                                probe_entities,
                                context=context,
                                full_doc_text=full_doc_text,
                                enable_chembl=enable_chembl,
                                chembl_severity_threshold=chembl_severity_threshold,
                                chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                                chembl_exempt_carbenes=chembl_exempt_carbenes,
                                allow_coordination_complexes=allow_coordination_complexes,
                            )
                            if len(fresh_findings) == len(entities):
                                for idx in sorted(markush_to_concrete_indices):
                                    findings[idx] = fresh_findings[idx]
                        for idx in sorted(changed_indices - markush_to_concrete_indices):
                            findings[idx] = _call_reverify_oracle(
                                entities[idx],
                                findings[idx],
                                enable_chembl=enable_chembl,
                                chembl_severity_threshold=chembl_severity_threshold,
                                chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                                chembl_exempt_carbenes=chembl_exempt_carbenes,
                                allow_coordination_complexes=allow_coordination_complexes,
                            )
                    else:
                        findings = _call_verify_oracle(
                            entities,
                            context=context,
                            full_doc_text=full_doc_text,
                            enable_chembl=enable_chembl,
                            chembl_severity_threshold=chembl_severity_threshold,
                            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                            chembl_exempt_carbenes=chembl_exempt_carbenes,
                            allow_coordination_complexes=allow_coordination_complexes,
                        )
                        if len(findings) != len(entities):
                            findings = None
                    _restore_dative_ring_fallback_marks(entities, dative_fallback_indices)
                for idx in flagged_improvements:
                    entities[idx].provenance_status = "mismatch_flagged"
                    if findings and idx < len(findings):
                        findings[idx].provenance_status = "mismatch_flagged"
                        findings[idx].passed = False
                _reappend_notes(entities, rejection_notes)
            except Exception as exc:
                logger.warning(f"RDKit/Oracle self-correction call failed: {exc}")
                break

    # Deterministic last-resort override: the prose IUPAC heading resolves unambiguously,
    # the drawing disagrees on connectivity (or failed RDKit parsing), and prose constraints agree.
    if enable_oracle and findings and len(findings) == len(entities):
        override_notes: dict[int, list[str]] = {}
        skipped_override_notes: dict[int, list[str]] = {}
        for idx, (ent, f) in enumerate(zip(entities, findings, strict=True)):
            is_rdkit_invalid = not ent.smiles_valid
            if (
                f.provenance_status != "mismatch_flagged"
                or not f.expected_smiles
                or (not f.connectivity_conflict and not is_rdkit_invalid)
                or _is_markush_smiles(ent.smiles)
            ):
                continue
            if idx in trust_drawing_reasons:
                reason = trust_drawing_reasons[idx]
                skipped_override_notes[idx] = [
                    f"deterministic override skipped (VLM trusted drawing: {reason})"
                    if reason
                    else "deterministic override skipped (VLM trusted drawing)"
                ]
                continue
            ok, can, _err, used_dative_fallback = _validate_and_canonicalize_impl(
                f.expected_smiles,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            if not ok:
                continue
            if _candidate_violations(
                can,
                f,
                allow_coordination_complexes=allow_coordination_complexes,
            ):
                continue
            from rdkit.Chem import rdMolDescriptors

            can_mol = _parse_oracle_mol(
                can,
                allow_coordination_complexes=allow_coordination_complexes,
            )
            if can_mol is None or (
                enable_chembl
                and _call_chembl_simple(
                    can_mol,
                    severity_threshold=chembl_severity_threshold,
                    exempt_macrocycles=chembl_exempt_macrocycles,
                    exempt_carbenes=chembl_exempt_carbenes,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
            ):
                continue
            candidate_formulas = _finding_expected_formulas(f)
            if candidate_formulas:
                with _RDKIT_CAPTURE_LOCK:
                    can_formula = rdMolDescriptors.CalcMolFormula(can_mol)
                if not any(
                    formulas_compatible(can_formula, exp_f, context=f.expected_adduct_context)
                    for exp_f in candidate_formulas
                ):
                    continue
            if _drops_metal_center(
                ent.smiles,
                can,
                allow_coordination_complexes=allow_coordination_complexes,
            ):
                continue
            replacements[ent.smiles] = can
            ent.smiles = can
            ent.smiles_valid = True
            ent.rdkit_error = None
            _sync_dative_ring_fallback_state(
                ent, dative_fallback_indices, idx, used_dative_fallback
            )
            override_notes[idx] = ["overridden from prose IUPAC heading (stereo may be lost)"]
        if override_notes:
            for idx in sorted(override_notes):
                findings[idx] = _call_reverify_oracle(
                    entities[idx],
                    findings[idx],
                    enable_chembl=enable_chembl,
                    chembl_severity_threshold=chembl_severity_threshold,
                    chembl_exempt_macrocycles=chembl_exempt_macrocycles,
                    chembl_exempt_carbenes=chembl_exempt_carbenes,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
            _reappend_notes(entities, override_notes)
        if skipped_override_notes:
            _reappend_notes(entities, skipped_override_notes)
        _restore_dative_ring_fallback_marks(entities, dative_fallback_indices)

    if enable_oracle:
        rt_mode = str(getattr(mol_cfg, "visual_roundtrip_mode", "unverified_risky") or "off")
        rt_min_chain = int(getattr(mol_cfg, "visual_roundtrip_min_chain_carbons", 6) or 6)
        rt_min_heavy = int(getattr(mol_cfg, "visual_roundtrip_min_heavy_atoms", 35) or 35)
        _run_visual_roundtrip_check(
            entities,
            crop_paths,
            client,
            replacements,
            mode=rt_mode,
            min_chain_carbons=rt_min_chain,
            min_heavy_atoms=rt_min_heavy,
            resolved_model=resolved_model,
            resolved_temp=resolved_temp,
            resolved_tokens=resolved_tokens,
            resolved_res=resolved_res,
            enable_chembl=enable_chembl,
            chembl_severity_threshold=chembl_severity_threshold,
            chembl_exempt_macrocycles=chembl_exempt_macrocycles,
            chembl_exempt_carbenes=chembl_exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
            resolved_provider=resolved_provider,
            resolved_tlevel=resolved_tlevel,
            resolved_tbudget=resolved_tbudget,
            findings=findings,
        )

    return entities, replacements

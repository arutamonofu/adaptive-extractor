"""Chemistry-domain field validators (lazy-loaded only when declared in schema)."""

from __future__ import annotations

import functools
import re
import threading
from typing import Any, Optional, Tuple

from ae.core.schema.validators import FieldValidationResult

# RDKit's CaptureErrorLog and log levels are process-global, not thread-local:
# all RDKit/ChEMBL work and log disabling must share one reentrant lock.
RDKIT_CAPTURE_LOCK = threading.RLock()
_RDKIT_LOGS_DISABLED = False

_DEFAULT_NULL_SENTINELS = frozenset({"nan", "n/a", "null", "none"})
_STEREO_TOKENS = ("@", "/", "\\")
_INCHIKEY_RE = re.compile(r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$")
_NON_METAL_ATOMIC_NUMS = frozenset(
    {
        0,   # dummy '*'
        1,   # H
        2,   # He
        5,   # B
        6,   # C
        7,   # N
        8,   # O
        9,   # F
        10,  # Ne
        14,  # Si
        15,  # P
        16,  # S
        17,  # Cl
        18,  # Ar
        32,  # Ge
        33,  # As
        34,  # Se
        35,  # Br
        36,  # Kr
        51,  # Sb
        52,  # Te
        53,  # I
        54,  # Xe
        85,  # At
        86,  # Rn
        118, # Og
    }
)
_SALT_COUNTERION_METAL_ATOMIC_NUMS = frozenset(
    {
        3,   # Li
        11,  # Na
        12,  # Mg
        19,  # K
        20,  # Ca
        37,  # Rb
        38,  # Sr
        55,  # Cs
        56,  # Ba
    }
)


def ensure_rdkit_logs_disabled(rdBase: Any) -> None:
    """Disable RDKit stderr log spam once per process (thread-safe)."""
    global _RDKIT_LOGS_DISABLED
    if _RDKIT_LOGS_DISABLED:
        return
    with RDKIT_CAPTURE_LOCK:
        if _RDKIT_LOGS_DISABLED:
            return
        rdBase.DisableLog("rdApp.error")
        rdBase.DisableLog("rdApp.warning")
        _RDKIT_LOGS_DISABLED = True


def _import_rdkit() -> Tuple[Any, Any]:
    """Lazily import RDKit Chem and rdBase with consistent error message."""
    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        raise RuntimeError(
            "RDKit is required for the 'smiles' field validator. "
            "Install optional chemistry dependencies "
            "(e.g. `pip install adaptive-extractor[chemistry]`)."
        ) from exc

    ensure_rdkit_logs_disabled(rdBase)
    return Chem, rdBase


def _is_metal_atom(atom: Any) -> bool:
    """Return True if a single RDKit atom is a metal."""
    return atom.GetAtomicNum() not in _NON_METAL_ATOMIC_NUMS


def _has_metal_atom(mol: Any) -> bool:
    """Return True if ``mol`` contains any metal atom."""
    return any(_is_metal_atom(atom) for atom in mol.GetAtoms())


def _is_coordination_metal_atom(atom: Any) -> bool:
    """Return True for metal atoms excluding alkali/alkaline-earth salt counterions."""
    atomic_num = atom.GetAtomicNum()
    return (
        atomic_num not in _NON_METAL_ATOMIC_NUMS
        and atomic_num not in _SALT_COUNTERION_METAL_ATOMIC_NUMS
    )


def _has_coordination_metal_atom(mol: Any) -> bool:
    """Return True if ``mol`` contains a coordination metal atom."""
    return any(_is_coordination_metal_atom(atom) for atom in mol.GetAtoms())


def _dative_bond_types(Chem: Any) -> set[Any]:
    """Return all RDKit dative bond enum values supported by the installed RDKit version."""
    types = {
        getattr(Chem.BondType, name, None)
        for name in ("DATIVE", "DATIVEL", "DATIVER", "DATIVEONE")
    }
    types.discard(None)
    return types


def _has_dative_bond(mol: Any) -> bool:
    """Return True if ``mol`` contains any RDKit dative coordination bond."""
    Chem, _ = _import_rdkit()
    dative_types = _dative_bond_types(Chem)
    return any(bond.GetBondType() in dative_types for bond in mol.GetBonds())


def _has_coordination_metal_neighbor(atom: Any, Chem: Any = None) -> bool:
    """Return True if ``atom`` is bonded to a metal or coordination dummy placeholder.

    A dummy atom (``[*:k]``, atomic number 0) only counts as a coordination center
    when its bond to ``atom`` is dative, or when the molecule has no explicit metal
    and the dummy participates in a dative coordination bond. Plain Markush
    attachments must not mask invalid organic valence.
    """
    if Chem is None:
        Chem, _ = _import_rdkit()
    mol = atom.GetOwningMol()
    dummy_neighbors = []
    for neighbor in atom.GetNeighbors():
        if _is_metal_atom(neighbor):
            return True
        if neighbor.GetAtomicNum() == 0:
            dummy_neighbors.append(neighbor)
    if not dummy_neighbors:
        return False

    dative_types = _dative_bond_types(Chem)
    has_explicit_metal = any(_is_metal_atom(other) for other in mol.GetAtoms())
    for dummy in dummy_neighbors:
        bond = mol.GetBondBetweenAtoms(atom.GetIdx(), dummy.GetIdx())
        if bond is not None and bond.GetBondType() in dative_types:
            return True
        if not has_explicit_metal and any(
            dummy_bond.GetBondType() in dative_types
            for dummy_bond in dummy.GetBonds()
        ):
            return True
    return False


def _is_coordinated_triple_donor_heteroatom(Chem: Any, atom: Any) -> bool:
    """Return True for neutral O(val 3)/N(val 4) triple-bonded to a metal-bound carbon.

    Tolerates neutral dative carbonyl (``M<-C#O``) and isocyanide (``M<-C#N-R``)
    spellings in coordination fallback without weakening organic valence checks.
    """
    atomic_num = atom.GetAtomicNum()
    if atomic_num not in (7, 8):
        return False
    if atom.GetFormalCharge() != 0:
        return False
    try:
        explicit_valence = atom.GetExplicitValence()
    except Exception:
        return False
    if atomic_num == 8 and explicit_valence != 3:
        return False
    if atomic_num == 7 and explicit_valence != 4:
        return False
    triple_carbons = []
    for bond in atom.GetBonds():
        if bond.GetBondType() != Chem.BondType.TRIPLE:
            continue
        other = bond.GetOtherAtom(atom)
        if other.GetAtomicNum() != 6:
            return False
        triple_carbons.append(other)
    if len(triple_carbons) != 1:
        return False
    return _has_coordination_metal_neighbor(triple_carbons[0], Chem)


def _find_unallowed_coordination_valence_error(Chem: Any, mol: Any) -> Optional[str]:
    """Return a valence error for a non-metal atom not attached to a metal center.

    Coordination fallback intentionally skips property sanitization so that metal
    valence/radical states and unusual dative graphs can survive. That must not make
    an isolated organic atom with an impossible valence valid.
    """
    try:
        problems = Chem.DetectChemistryProblems(Chem.Mol(mol))
    except Exception:
        return None
    for problem in problems:
        problem_type = str(problem.GetType() or "")
        if problem_type != "AtomValenceException":
            continue
        try:
            atom = mol.GetAtomWithIdx(problem.GetAtomIdx())
        except Exception:
            continue
        atomic_num = atom.GetAtomicNum()
        if atomic_num == 0 or atomic_num not in _NON_METAL_ATOMIC_NUMS:
            continue
        if _has_coordination_metal_neighbor(atom, Chem):
            continue
        if _is_coordinated_triple_donor_heteroatom(Chem, atom):
            continue
        message = str(problem.Message() or "atom valence violation").strip()
        return (
            f"invalid non-metal valence without a metal neighbor in SMILES "
            f"(atom #{atom.GetIdx()} {atom.GetSymbol()}): {message}"
        )
    return None


def _normalize_dative_to_single(mol: Any) -> Any:
    """Return a copy of ``mol`` with dative coordination bonds converted to single bonds."""
    with RDKIT_CAPTURE_LOCK:
        Chem, _ = _import_rdkit()
        dative_types = _dative_bond_types(Chem)
        rw = Chem.RWMol(mol)
        changed = False
        for bond in rw.GetBonds():
            if bond.GetBondType() in dative_types:
                bond.SetBondType(Chem.BondType.SINGLE)
                changed = True
        out = rw.GetMol()
        if changed:
            try:
                out.UpdatePropertyCache(strict=False)
            except Exception:
                pass
        return out


def _bond_stereo_compatible(
    Chem: Any,
    bond_a: Any,
    bond_b: Any,
    match: Tuple[int, ...],
) -> bool:
    """Return True if two mapped double bonds do not have conflicting E/Z or cis/trans stereo."""
    st_a = bond_a.GetStereo()
    st_b = bond_b.GetStereo()
    unspec = {Chem.BondStereo.STEREONONE, Chem.BondStereo.STEREOANY}
    if st_a in unspec or st_b in unspec:
        return True
    ez_set = {Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ}
    if st_a in ez_set and st_b in ez_set:
        return bool(st_a == st_b)

    cis_set = {Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOZ}
    is_cis_a = st_a in cis_set
    is_cis_b = st_b in cis_set
    sa_a = list(bond_a.GetStereoAtoms())
    sa_b = list(bond_b.GetStereoAtoms())
    if len(sa_a) != 2 or len(sa_b) != 2:
        return bool(st_a == st_b)
    mapped_b = {match[sa_b[0]], match[sa_b[1]]}
    flips = sum(1 for ref_a in sa_a if ref_a not in mapped_b)
    if flips % 2 == 1:
        is_cis_b = not is_cis_b
    return is_cis_a == is_cis_b


def _stereo_compatible_without_conflict(mol_a: Any, mol_b: Any) -> bool:
    """Return True if there is a graph isomorphism with zero conflicting chiral/bond stereo."""
    with RDKIT_CAPTURE_LOCK:
        Chem, _ = _import_rdkit()
        chiral_a = dict(
            Chem.FindMolChiralCenters(mol_a, includeUnassigned=True, useLegacyImplementation=False)
        )
        chiral_b = dict(
            Chem.FindMolChiralCenters(mol_b, includeUnassigned=True, useLegacyImplementation=False)
        )
        matches = mol_a.GetSubstructMatches(
            mol_b, useChirality=False, uniquify=False, maxMatches=1000
        )
        num_atoms = mol_b.GetNumAtoms()
        for match in matches:
            if any(
                mol_a.GetAtomWithIdx(match[i]).GetAtomicNum()
                != mol_b.GetAtomWithIdx(i).GetAtomicNum()
                for i in range(num_atoms)
            ):
                continue
            chiral_ok = True
            for b_idx, lbl_b in chiral_b.items():
                if lbl_b in ("?", ""):
                    continue
                lbl_a = chiral_a.get(match[b_idx], "?")
                if lbl_a not in ("?", "") and lbl_a != lbl_b:
                    chiral_ok = False
                    break
            if not chiral_ok:
                continue

            bond_ok = True
            for bond_b in mol_b.GetBonds():
                if bond_b.GetBondType() != Chem.BondType.DOUBLE:
                    continue
                bond_a = mol_a.GetBondBetweenAtoms(
                    match[bond_b.GetBeginAtomIdx()],
                    match[bond_b.GetEndAtomIdx()],
                )
                if bond_a is None or not _bond_stereo_compatible(Chem, bond_a, bond_b, match):
                    bond_ok = False
                    break
            if bond_ok:
                return True
        return False


def _is_coordination_mol(mol: Any) -> bool:
    """Return True if ``mol`` represents a metal-containing or dative coordination graph."""
    return _has_metal_atom(mol) or _has_dative_bond(mol)


def _parse_smiles_mol(
    value: Any,
    *,
    allow_dummy_atoms: bool = False,
    allow_fragments: bool = True,
    allow_coordination_complexes: bool = False,
) -> Tuple[Optional[Any], Optional[str]]:
    """Parse and validate a SMILES string into an RDKit Mol, returning (mol, error)."""
    if not isinstance(value, str):
        return None, f"expected SMILES string, got {type(value).__name__}"

    clean_smiles = value.strip()
    if not clean_smiles:
        return None, "empty SMILES string"

    with RDKIT_CAPTURE_LOCK:
        Chem, _ = _import_rdkit()
        mol = Chem.MolFromSmiles(clean_smiles)
        if mol is None and allow_coordination_complexes:
            raw = Chem.MolFromSmiles(clean_smiles, sanitize=False)
            if raw is not None and _is_coordination_mol(raw):
                for frag in Chem.GetMolFrags(raw, asMols=True, sanitizeFrags=False):
                    if not _is_coordination_mol(frag):
                        try:
                            Chem.SanitizeMol(frag)
                        except Exception as exc:
                            detail = str(exc).strip() or "organic fragment sanitization failed"
                            return (
                                None,
                                f"invalid organic fragment in coordination SMILES: {detail}",
                            )
                flags = (
                    Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                )
                try:
                    Chem.SanitizeMol(raw, flags)
                    raw.UpdatePropertyCache(strict=False)
                    valence_error = _find_unallowed_coordination_valence_error(Chem, raw)
                    if valence_error:
                        return None, valence_error
                    mol = raw
                except Exception:
                    raw_meta = Chem.MolFromSmiles(clean_smiles, sanitize=False)
                    if raw_meta is not None:
                        meta_flags = flags ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                        try:
                            Chem.SanitizeMol(raw_meta, meta_flags)
                            raw_meta.UpdatePropertyCache(strict=False)
                            valence_error = _find_unallowed_coordination_valence_error(
                                Chem, raw_meta
                            )
                            if valence_error:
                                return None, valence_error
                            mol = raw_meta
                        except Exception as exc:
                            detail = str(exc).strip() or "coordination sanitization failed"
                            return (
                                None,
                                f"coordination SMILES sanitization failed: {detail}",
                            )
        if mol is None:
            return None, f"invalid SMILES syntax or valence: {clean_smiles!r}"

        if not allow_dummy_atoms:
            dummy_labels = []
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom_map = atom.GetAtomMapNum()
                    isotope = atom.GetIsotope()
                    if atom_map:
                        dummy_labels.append(f"[*:{atom_map}]")
                    elif isotope:
                        dummy_labels.append(f"[{isotope}*]")
                    else:
                        dummy_labels.append("*")
            if dummy_labels:
                unique_labels = ", ".join(dict.fromkeys(dummy_labels))
                return None, (
                    f"unresolved Markush/dummy atom placeholder(s) ({unique_labels}) "
                    f"in SMILES {clean_smiles!r}"
                )

        if not allow_fragments and len(Chem.GetMolFrags(mol)) > 1:
            return None, f"disconnected fragments are not allowed in SMILES {clean_smiles!r}"

        return mol, None


def _canonicalize_mol_to_smiles(
    mol: Any,
    *,
    canonicalize_tautomers: bool = True,
    isomeric: bool = True,
) -> str:
    """Canonicalize an RDKit Mol (optionally tautomer-normalized) to SMILES."""
    with RDKIT_CAPTURE_LOCK:
        Chem, _ = _import_rdkit()
        canon_mol = mol
        if canonicalize_tautomers and not _is_coordination_mol(mol):
            try:
                from rdkit.Chem.MolStandardize import rdMolStandardize

                te = rdMolStandardize.TautomerEnumerator()
                te.SetRemoveSp3Stereo(not isomeric)
                te.SetRemoveBondStereo(not isomeric)
                canon_mol = te.Canonicalize(mol)
            except Exception:
                canon_mol = mol
        return str(Chem.MolToSmiles(canon_mol, isomericSmiles=isomeric))


@functools.lru_cache(maxsize=8192)
def _canonicalize_smiles_cached(
    clean_smiles: str,
    allow_dummy_atoms: bool,
    allow_fragments: bool,
    canonicalize_tautomers: bool,
    isomeric: bool,
    allow_coordination_complexes: bool = False,
) -> Tuple[Optional[str], Optional[str]]:
    """Parse and canonicalize a SMILES string with LRU caching."""
    mol, error = _parse_smiles_mol(
        clean_smiles,
        allow_dummy_atoms=allow_dummy_atoms,
        allow_fragments=allow_fragments,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    if mol is None:
        return None, error
    return (
        _canonicalize_mol_to_smiles(
            mol,
            canonicalize_tautomers=canonicalize_tautomers,
            isomeric=isomeric,
        ),
        None,
    )


def _get_record_field_value(record: Any, field_name: Optional[str]) -> Any:
    """Read a field from a Pydantic model/object or mapping record."""
    if record is None or not field_name:
        return None
    if isinstance(record, dict):
        return record.get(field_name)
    try:
        return getattr(record, field_name, None)
    except Exception:
        return None


_DEMETALLATION_REPAIR_HINT = (
    "Structured-output repair required: provide metal-free ligand SMILES separated by '.' "
    "(or recover the ligand from prose/IUPAC if OCSR failed); do not repeat the metallated SMILES."
)


def validate_smiles(
    value: Any,
    *,
    required: bool = True,
    allow_dummy_atoms: bool = False,
    allow_fragments: bool = True,
    canonicalize: bool = False,
    canonicalize_tautomers: bool = True,
    isomeric: bool = True,
    ignore_unassigned_stereo: bool = True,
    allow_null_sentinels: bool = True,
    allow_coordination_complexes: bool = False,
    demetallate_environment: bool = False,
    x_donor_protonation: str = "preserve",
    strip_inorganic_fragments: bool = False,
    smiles_type_field: str = "SMILES_type",
    metal_field: Optional[str] = "metal",
    record: Optional[Any] = None,
    **_kwargs: Any,
) -> FieldValidationResult:
    """Validate a SMILES string via RDKit syntax/valence and placeholder checks.

    Args:
        value: Candidate SMILES value.
        required: Whether the schema field is required.
        allow_dummy_atoms: Whether Markush dummy/attachment atoms (``*``, ``[*:1]``)
            are permitted (default ``False`` for final extraction).
        allow_fragments: Whether disconnected multi-component SMILES (``.``) are permitted.
        canonicalize: Whether to normalize valid SMILES to RDKit canonical form.
        canonicalize_tautomers: Whether to normalize tautomers during canonicalization.
        isomeric: Whether to preserve stereochemistry in canonical SMILES.
        ignore_unassigned_stereo: Whether missing stereochemistry on one side is
            tolerated during value comparison.
        allow_null_sentinels: Whether common missing-value tokens (e.g. ``"NaN"``)
            are skipped when ``required`` is ``False``.
        allow_coordination_complexes: Opt-in support for metal-ligand / dative SMILES
            using partial RDKit sanitization (without ``SANITIZE_PROPERTIES``).
        demetallate_environment: When true and ``record`` identifies this field as
            ``environment`` (via ``smiles_type_field``), run deterministic demetallation
            before validation/canonicalization and return the metal-free value.
        x_donor_protonation: X-type donor restoration policy passed to
            ``demetallate_coordination_smiles`` (``"preserve"`` or ``"protonate"``).
        strip_inorganic_fragments: Opt-in removal of carbon-free inorganic residual
            fragments during demetallation.
        smiles_type_field: Record field carrying the SMILES type (``environment`` vs ligand).
        metal_field: Optional record field carrying the target metal symbol.
        record: Optional record instance/dict used for record-aware validation.

    Returns:
        FieldValidationResult indicating validity and optional canonicalized value.
    """
    _ = ignore_unassigned_stereo
    if not isinstance(value, str):
        return FieldValidationResult(
            valid=False,
            value=value,
            error=f"expected SMILES string, got {type(value).__name__}",
        )

    clean_smiles = value.strip()
    if not clean_smiles:
        return FieldValidationResult(valid=False, value=value, error="empty SMILES string")

    if not required and allow_null_sentinels and clean_smiles.lower() in _DEFAULT_NULL_SENTINELS:
        return FieldValidationResult(valid=True, value=value)

    if demetallate_environment and record is not None:
        smiles_type = _get_record_field_value(record, smiles_type_field)
        if isinstance(smiles_type, str) and smiles_type.strip().lower() == "environment":
            from ae.core.schema.domain_tools.chemistry import (
                demetallate_coordination_smiles,
            )

            raw_metal = (
                _get_record_field_value(record, metal_field)
                if metal_field is not None
                else None
            )
            target_metal = (
                raw_metal.strip()
                if isinstance(raw_metal, str) and raw_metal.strip()
                else None
            )
            demet = demetallate_coordination_smiles(
                clean_smiles,
                target_metal=target_metal,
                isomeric=isomeric,
                x_donor_protonation=x_donor_protonation,
                strip_inorganic_fragments=strip_inorganic_fragments,
            )
            status = demet.get("status")
            if status in {"ok", "already_demetallated", "no_metal"}:
                effective_smiles = demet.get("smiles")
                if not isinstance(effective_smiles, str) or not effective_smiles.strip():
                    return FieldValidationResult(
                        valid=False,
                        value=value,
                        error=(
                            f"demetallation produced no metal-free SMILES (status={status}). "
                            f"{_DEMETALLATION_REPAIR_HINT}"
                        ),
                    )
                effective_mol, effective_err = _parse_smiles_mol(
                    effective_smiles,
                    allow_dummy_atoms=allow_dummy_atoms,
                    allow_fragments=allow_fragments,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
                if effective_mol is None:
                    detail = effective_err or "metal-free SMILES could not be parsed"
                    return FieldValidationResult(
                        valid=False,
                        value=value,
                        error=(
                            f"invalid demetallated SMILES: {detail}. "
                            f"{_DEMETALLATION_REPAIR_HINT}"
                        ),
                    )
                if _has_coordination_metal_atom(effective_mol):
                    return FieldValidationResult(
                        valid=False,
                        value=value,
                        error=(
                            "invalid demetallated SMILES: coordination metal atom(s) remain "
                            f"after demetallation. {_DEMETALLATION_REPAIR_HINT}"
                        ),
                    )
                if any(atom.GetAtomicNum() == 0 for atom in effective_mol.GetAtoms()):
                    return FieldValidationResult(
                        valid=False,
                        value=value,
                        error=(
                            "invalid demetallated SMILES: dummy/Markush atom(s) remain "
                            f"in the environment after demetallation. {_DEMETALLATION_REPAIR_HINT}"
                        ),
                    )
                canon, error = _canonicalize_smiles_cached(
                    effective_smiles,
                    allow_dummy_atoms,
                    allow_fragments,
                    canonicalize_tautomers if canonicalize else False,
                    isomeric,
                    allow_coordination_complexes,
                )
                if canon is None:
                    return FieldValidationResult(
                        valid=False,
                        value=value,
                        error=f"{error}. {_DEMETALLATION_REPAIR_HINT}",
                    )
                final_val = canon if canonicalize else effective_smiles
                return FieldValidationResult(valid=True, value=final_val)

            details = [str(demet.get("error") or f"demetallation status={status}")]
            if demet.get("warnings"):
                details.append(f"warnings={demet['warnings']}")
            if demet.get("candidate_smiles"):
                details.append(f"candidate={demet['candidate_smiles']}")
            return FieldValidationResult(
                valid=False,
                value=value,
                error=(
                    f"demetallation failed ({status}): {'; '.join(details)}. "
                    f"{_DEMETALLATION_REPAIR_HINT}"
                ),
            )

    canon, error = _canonicalize_smiles_cached(
        clean_smiles,
        allow_dummy_atoms,
        allow_fragments,
        canonicalize_tautomers if canonicalize else False,
        isomeric,
        allow_coordination_complexes,
    )
    if canon is None:
        return FieldValidationResult(valid=False, value=value, error=error)

    final_val = canon if canonicalize else value
    return FieldValidationResult(valid=True, value=final_val)


def _compare_dative_normalized(
    clean_a: str,
    clean_b: str,
    *,
    isomeric: bool,
    ignore_unassigned_stereo: bool,
    allow_dummy_atoms: bool,
    allow_fragments: bool,
) -> Tuple[Optional[bool], Optional[str]]:
    """Compare coordination complexes after normalizing dative bonds to single bonds."""
    with RDKIT_CAPTURE_LOCK:
        mol_a, _ = _parse_smiles_mol(
            clean_a,
            allow_dummy_atoms=allow_dummy_atoms,
            allow_fragments=allow_fragments,
            allow_coordination_complexes=True,
        )
        mol_b, _ = _parse_smiles_mol(
            clean_b,
            allow_dummy_atoms=allow_dummy_atoms,
            allow_fragments=allow_fragments,
            allow_coordination_complexes=True,
        )
        if mol_a is None or mol_b is None or not (
            _is_coordination_mol(mol_a) or _is_coordination_mol(mol_b)
        ):
            return False, "topology_mismatch"
        norm_a = _normalize_dative_to_single(mol_a)
        norm_b = _normalize_dative_to_single(mol_b)
        norm_flat_a = _canonicalize_mol_to_smiles(
            norm_a, canonicalize_tautomers=False, isomeric=False
        )
        norm_flat_b = _canonicalize_mol_to_smiles(
            norm_b, canonicalize_tautomers=False, isomeric=False
        )
        same_graph = norm_flat_a == norm_flat_b or (
            norm_a.HasSubstructMatch(norm_b, useChirality=False)
            and norm_b.HasSubstructMatch(norm_a, useChirality=False)
        )
        if not same_graph:
            return False, "topology_mismatch"
        if not isomeric:
            return True, None
        norm_iso_a = _canonicalize_mol_to_smiles(
            norm_a, canonicalize_tautomers=False, isomeric=True
        )
        norm_iso_b = _canonicalize_mol_to_smiles(
            norm_b, canonicalize_tautomers=False, isomeric=True
        )
        if norm_iso_a == norm_iso_b:
            return True, None
        if ignore_unassigned_stereo and _stereo_compatible_without_conflict(norm_a, norm_b):
            return True, None
        return False, "stereo_diff"


def compare_smiles_values(
    val_a: Any,
    val_b: Any,
    *,
    isomeric: bool = True,
    ignore_unassigned_stereo: bool = True,
    canonicalize_tautomers: bool = True,
    allow_dummy_atoms: bool = False,
    allow_fragments: bool = True,
    allow_coordination_complexes: bool = False,
    **_kwargs: Any,
) -> Tuple[Optional[bool], Optional[str]]:
    """Compare two SMILES values with configurable stereochemistry handling."""
    if not isinstance(val_a, str) or not isinstance(val_b, str):
        return False, "invalid_smiles"
    clean_a = val_a.strip()
    clean_b = val_b.strip()
    if not clean_a or not clean_b:
        return False, "invalid_smiles"

    if not isomeric:
        flat_a, err_a = _canonicalize_smiles_cached(
            clean_a,
            allow_dummy_atoms,
            allow_fragments,
            canonicalize_tautomers,
            False,
            allow_coordination_complexes,
        )
        flat_b, err_b = _canonicalize_smiles_cached(
            clean_b,
            allow_dummy_atoms,
            allow_fragments,
            canonicalize_tautomers,
            False,
            allow_coordination_complexes,
        )
        if flat_a is None or flat_b is None or err_a is not None or err_b is not None:
            return False, "invalid_smiles"
        if flat_a == flat_b:
            return True, None
        if allow_coordination_complexes:
            return _compare_dative_normalized(
                clean_a,
                clean_b,
                isomeric=False,
                ignore_unassigned_stereo=ignore_unassigned_stereo,
                allow_dummy_atoms=allow_dummy_atoms,
                allow_fragments=allow_fragments,
            )
        return False, "topology_mismatch"

    iso_a, err_a = _canonicalize_smiles_cached(
        clean_a,
        allow_dummy_atoms,
        allow_fragments,
        canonicalize_tautomers,
        True,
        allow_coordination_complexes,
    )
    iso_b, err_b = _canonicalize_smiles_cached(
        clean_b,
        allow_dummy_atoms,
        allow_fragments,
        canonicalize_tautomers,
        True,
        allow_coordination_complexes,
    )
    if iso_a is None or iso_b is None or err_a is not None or err_b is not None:
        return False, "invalid_smiles"
    if iso_a == iso_b:
        return True, None

    flat_a, _ = _canonicalize_smiles_cached(
        clean_a,
        allow_dummy_atoms,
        allow_fragments,
        canonicalize_tautomers,
        False,
        allow_coordination_complexes,
    )
    flat_b, _ = _canonicalize_smiles_cached(
        clean_b,
        allow_dummy_atoms,
        allow_fragments,
        canonicalize_tautomers,
        False,
        allow_coordination_complexes,
    )
    if flat_a != flat_b:
        if allow_coordination_complexes:
            return _compare_dative_normalized(
                clean_a,
                clean_b,
                isomeric=True,
                ignore_unassigned_stereo=ignore_unassigned_stereo,
                allow_dummy_atoms=allow_dummy_atoms,
                allow_fragments=allow_fragments,
            )
        return False, "topology_mismatch"

    if not ignore_unassigned_stereo:
        return False, "stereo_diff"

    mol_a, _ = _parse_smiles_mol(
        iso_a,
        allow_dummy_atoms=allow_dummy_atoms,
        allow_fragments=allow_fragments,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    mol_b, _ = _parse_smiles_mol(
        iso_b,
        allow_dummy_atoms=allow_dummy_atoms,
        allow_fragments=allow_fragments,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    if (
        mol_a is not None
        and mol_b is not None
        and _stereo_compatible_without_conflict(mol_a, mol_b)
    ):
        return True, None

    return False, "stereo_diff"


setattr(validate_smiles, "compare_values", compare_smiles_values)


@functools.lru_cache(maxsize=4096)
def _parse_and_canonicalize_inchi(
    clean_inchi: str,
) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """Validate and canonicalize an InChI string, returning (canon_inchi, inchikey, error)."""
    if not clean_inchi.startswith("InChI="):
        return None, None, f"InChI string must start with 'InChI=': {clean_inchi!r}"
    with RDKIT_CAPTURE_LOCK:
        Chem, _ = _import_rdkit()
        mol = Chem.MolFromInchi(clean_inchi)
        if mol is None:
            return None, None, f"invalid InChI string: {clean_inchi!r}"
        canon = Chem.MolToInchi(mol) or clean_inchi
        inchikey = Chem.MolToInchiKey(mol) or None
        return canon, inchikey, None


def validate_inchi(
    value: Any,
    *,
    required: bool = True,
    canonicalize: bool = False,
    allow_null_sentinels: bool = True,
    **_kwargs: Any,
) -> FieldValidationResult:
    """Validate an InChI string via RDKit ``Chem.MolFromInchi``."""
    if not isinstance(value, str):
        return FieldValidationResult(
            valid=False,
            value=value,
            error=f"expected InChI string, got {type(value).__name__}",
        )

    clean_inchi = value.strip()
    if not clean_inchi:
        return FieldValidationResult(valid=False, value=value, error="empty InChI string")

    if not required and allow_null_sentinels and clean_inchi.lower() in _DEFAULT_NULL_SENTINELS:
        return FieldValidationResult(valid=True, value=value)

    canon, _, error = _parse_and_canonicalize_inchi(clean_inchi)
    if canon is None:
        return FieldValidationResult(valid=False, value=value, error=error)

    final_val = canon if canonicalize else value
    return FieldValidationResult(valid=True, value=final_val)


def compare_inchi_values(
    val_a: Any,
    val_b: Any,
    **_: Any,
) -> Tuple[Optional[bool], Optional[str]]:
    """Compare two InChI strings via RDKit canonicalization and connectivity layer."""
    if not isinstance(val_a, str) or not isinstance(val_b, str):
        return False, "invalid_inchi"
    clean_a = val_a.strip()
    clean_b = val_b.strip()
    if not clean_a or not clean_b:
        return False, "invalid_inchi"

    canon_a, key_a, err_a = _parse_and_canonicalize_inchi(clean_a)
    canon_b, key_b, err_b = _parse_and_canonicalize_inchi(clean_b)
    if canon_a is None or canon_b is None or err_a is not None or err_b is not None:
        return False, "invalid_inchi"

    if canon_a == canon_b:
        return True, None
    if key_a and key_b and key_a[:14] != key_b[:14]:
        return False, "topology_mismatch"
    return False, "inchi_mismatch"


setattr(validate_inchi, "compare_values", compare_inchi_values)


def validate_inchikey(
    value: Any,
    *,
    required: bool = True,
    canonicalize: bool = False,
    allow_null_sentinels: bool = True,
    **_: Any,
) -> FieldValidationResult:
    """Validate a standard 27-character InChIKey (``XXXXXXXXXXXXXX-YYYYYYYYYY-Z``)."""
    if not isinstance(value, str):
        return FieldValidationResult(
            valid=False,
            value=value,
            error=f"expected InChIKey string, got {type(value).__name__}",
        )

    clean_key = value.strip()
    if not clean_key:
        return FieldValidationResult(valid=False, value=value, error="empty InChIKey string")

    if not required and allow_null_sentinels and clean_key.lower() in _DEFAULT_NULL_SENTINELS:
        return FieldValidationResult(valid=True, value=value)

    if not _INCHIKEY_RE.fullmatch(clean_key):
        return FieldValidationResult(
            valid=False,
            value=value,
            error=f"invalid InChIKey format: {clean_key!r}",
        )

    return FieldValidationResult(valid=True, value=clean_key if canonicalize else value)


def compare_inchikey_values(
    val_a: Any,
    val_b: Any,
    *,
    connectivity_only: bool = False,
    **_: Any,
) -> Tuple[Optional[bool], Optional[str]]:
    """Compare two InChIKey strings with optional connectivity-block-only matching."""
    if not isinstance(val_a, str) or not isinstance(val_b, str):
        return False, "invalid_inchikey"
    clean_a = val_a.strip()
    clean_b = val_b.strip()
    if not _INCHIKEY_RE.fullmatch(clean_a) or not _INCHIKEY_RE.fullmatch(clean_b):
        return False, "invalid_inchikey"

    if connectivity_only:
        return (True, None) if clean_a[:14] == clean_b[:14] else (False, "topology_mismatch")
    if clean_a == clean_b:
        return True, None
    if clean_a[:14] != clean_b[:14]:
        return False, "topology_mismatch"
    return False, "inchikey_mismatch"


setattr(validate_inchikey, "compare_values", compare_inchikey_values)

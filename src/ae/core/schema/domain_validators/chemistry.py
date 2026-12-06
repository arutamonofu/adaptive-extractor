"""Chemistry-domain field validators (lazy-loaded only when declared in schema)."""

from __future__ import annotations

import functools
import re
from typing import Any, Optional, Tuple

from ae.core.schema.validators import FieldValidationResult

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

    rdBase.DisableLog("rdApp.error")
    rdBase.DisableLog("rdApp.warning")
    return Chem, rdBase


def _has_metal_atom(mol: Any) -> bool:
    """Return True if ``mol`` contains any metal atom."""
    return any(atom.GetAtomicNum() not in _NON_METAL_ATOMIC_NUMS for atom in mol.GetAtoms())


def _has_dative_bond(mol: Any) -> bool:
    """Return True if ``mol`` contains any RDKit dative coordination bond."""
    Chem, _ = _import_rdkit()
    return any(bond.GetBondType() == Chem.BondType.DATIVE for bond in mol.GetBonds())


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

    Chem, _ = _import_rdkit()
    mol = Chem.MolFromSmiles(clean_smiles)
    if mol is None and allow_coordination_complexes:
        raw = Chem.MolFromSmiles(clean_smiles, sanitize=False)
        if raw is not None and _is_coordination_mol(raw):
            organic_frags_valid = True
            for frag in Chem.GetMolFrags(raw, asMols=True, sanitizeFrags=False):
                if not _is_coordination_mol(frag):
                    try:
                        Chem.SanitizeMol(frag)
                    except Exception:
                        organic_frags_valid = False
                        break
            if organic_frags_valid:
                flags = (
                    Chem.SanitizeFlags.SANITIZE_ALL
                    ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES
                )
                try:
                    Chem.SanitizeMol(raw, flags)
                    raw.UpdatePropertyCache(strict=False)
                    mol = raw
                except Exception:
                    raw_meta = Chem.MolFromSmiles(clean_smiles, sanitize=False)
                    if raw_meta is not None:
                        meta_flags = flags ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
                        try:
                            Chem.SanitizeMol(raw_meta, meta_flags)
                            raw_meta.UpdatePropertyCache(strict=False)
                            mol = raw_meta
                        except Exception:
                            mol = None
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
    **_: Any,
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
    **_: Any,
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
        return False, "topology_mismatch"

    has_stereo_a = any(tok in iso_a for tok in _STEREO_TOKENS)
    has_stereo_b = any(tok in iso_b for tok in _STEREO_TOKENS)
    if ignore_unassigned_stereo and (not has_stereo_a or not has_stereo_b):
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
    **_: Any,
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

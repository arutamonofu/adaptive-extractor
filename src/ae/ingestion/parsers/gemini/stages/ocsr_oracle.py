"""Deterministic cross-modal semantic OCSR oracle (EXP-01B / G-OCSR-1).

Verifies VLM-extracted SMILES against:
1. RDKit syntax/valence canonicalization
2. ChEMBL structure pipeline checks (`checker.check_molblock`)
3. Molecular Formula / HRMS / ESI-MS cross-checks extracted from surrounding text
4. IUPAC -> InChIKey (14/27) & explicit substituent motif checks via local `py2opsin`
5. Markush assembly verification via `assemble_markush_single`
"""

from __future__ import annotations

import importlib.util
import logging
import re
import shutil
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from ae.core.schema.domain_validators.chemistry import (
    RDKIT_CAPTURE_LOCK,
    _has_dative_bond,
    _is_coordination_mol,
    _is_metal_atom,
)

logger = logging.getLogger(__name__)

ProvenanceStatus = Literal["verified_exact", "unverified_valid", "mismatch_flagged"]

_OPSIN_TIMEOUT_S = 30.0
_MAX_LABEL_RANGE_EXPANSION = 100
_MAX_MARKUSH_MEMBERS = 5
_MARKUSH_DUMMY_TOKEN_RE = re.compile(r"\[\*:(\d+)\]|\[(\d+)\*\]")

_SUBSCRIPT_TRANSLATION = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_FORMULA_ELEMENT_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
_FORMULA_FULL_RE = re.compile(r"^(?:[A-Z][a-z]?\d*)+$")
_VALID_ELEMENTS = frozenset({
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og", "D", "T",
})
_FORMULA_CANDIDATE_RE = re.compile(
    r"(?i:\b(?:HRMS\b|ESI-?MS\b|MS\b|Anal\.?\s*Calcd\.?(?:\s+for\b)?|"
    r"Calcd\.?\s+for\b|Molecular\s+Formula\b))"
    r"(?:[^.\n;]|\.(?=\d)){0,80}?\b"
    r"(?!IC\d|EC\d|LD\d|LC\d|GI\d|CC\d)"
    r"([A-Z](?:[a-z]?(?:\d+|_\{?\d+\}?)[A-Z][A-Za-z0-9_{}()\[\]\\]*"
    r"|[A-Za-z0-9_{}()\[\]\\]*H[A-Za-z0-9_{}()\[\]\\]*\d[A-Za-z0-9_{}()\[\]\\]*)"
    r"(?:[·•・*](?:[nx]\s*)?(?:\d+(?:\.\d+)?)?[A-Z][A-Za-z0-9_{}()\[\]\\]*)*)",
)
_ADDUCT_TOKENS_RE = r"Na|K|NH4|Cl|HCOO|2H|H\s*-\s*H2O"
_ADDUCT_SUFFIX_RE = re.compile(
    rf"(?:\[\s*M\s*\+\s*({_ADDUCT_TOKENS_RE})\s*\](?:\s*\^?\s*(?:2\+|2-|\+|-))?"
    rf"|\(\s*M\s*\+\s*({_ADDUCT_TOKENS_RE})\s*\)(?:\s*\^?\s*(?:2\+|2-|\+|-))?"
    rf"|\bM\s*\+\s*({_ADDUCT_TOKENS_RE})\s*\^?\s*(?:2\+|2-|\+|-))",
    re.IGNORECASE,
)
_ADDUCT_TAG_MAP = {
    "NA": "[M+Na]+",
    "K": "[M+K]+",
    "NH4": "[M+NH4]+",
    "CL": "[M+Cl]-",
    "HCOO": "[M+HCOO]-",
    "2H": "[M+2H]2+",
    "H-H2O": "[M+H-H2O]+",
}
_SUBSTITUENT_LOCANT_RE = re.compile(
    r"\b(\d+(?:,\d+)*-(?:[a-z]+-)+(?:\d+(?:,\d+)*-)?[a-z]+(?:phenyl|pyridin-\d-yl|benzyl|benzoyl)"
    r"|\d+(?:,\d+)*-(?:di|tri|tetra)?(?:chloro|fluoro|bromo|iodo|methyl|methoxy|nitro|hydroxy|amino|trifluoromethyl)(?:phenyl|pyridin-\d-yl|benzyl|benzoyl)"
    r"|(?:[omp]-|pyridin-[234]-yl\b)"
    r"(?:(?:chloro|fluoro|bromo|iodo|methyl|methoxy|nitro)(?:phenyl|benzyl|benzoyl))?)\b",
    re.IGNORECASE,
)
_IUPAC_HEADING_RE = re.compile(
    r"(?:^|\n)\s*(?:#{1,6}\s*)?(?:\*{1,2})?"
    r"(?!(?i:Figure|Fig\.?|Scheme|Table|Chart)\b)"
    r"(?:\d+(?:\.\d+)*\.?\s+)?"
    r"(?P<name>[^\n]{12,240}?(?:yl|one|amide|ate|acid|azole|dine|ene|ol|ane|ine|ide))"
    r"\s*\(\s*(?P<label>[A-Za-z0-9\-]+)\s*\)(?:\*{1,2})?(?:\s|$)",
    re.MULTILINE,
)
_EXPLICIT_COMPOUND_ID_RE = re.compile(
    r"\b(?i:Compound|compd\.?|hybrid)\s+([A-Za-z0-9][A-Za-z0-9\-]{0,7})\b"
    r"|\(([0-9]{1,3}[a-z]?)\)"
    r"|(?<!Scheme\s)(?<!Figure\s)(?<!Fig\.\s)(?<!Fig\s)(?<!Table\s)(?<!Chart\s)(?<!Entry\s)(?<!Page\s)(?<!Section\s)"
    r"\b([0-9]{1,3}[a-z]?)(?=\s*(?:,(?!\d)|(?i:which|had|with|showed)|:))",
)
_PANEL_LABEL_TOKEN = r"(?:[A-Za-z]|[0-9]{1,3}[A-Za-z]?)"
_EXPLICIT_PANEL_LABEL_RE = re.compile(
    rf"\*\*\s*({_PANEL_LABEL_TOKEN})\s*\*\*"
    rf"|(?:^|[;\n])\s*[-*]?\s*\*{{0,2}}({_PANEL_LABEL_TOKEN})\*{{0,2}}"
    r"\s*(?:[=—–:-])"
    rf"|(?<![A-Za-z0-9])(?<!Scheme\s)(?<!Figure\s)(?<!Fig\.\s)(?<!Fig\s)(?<!Table\s)(?<!Chart\s)(?<!Panel\s)"
    rf"\*{{0,2}}((?:[A-Z]|[0-9]{{1,3}}[A-Za-z]?))\*{{0,2}}"
    r"\s*(?:[=—–:-])",
    re.MULTILINE,
)
_VISUAL_BLOCK_RE = re.compile(
    r"<visual\b[^>]*>.*?</visual\s*>|<visual\b[^>]*/\s*>",
    re.IGNORECASE | re.DOTALL,
)

# Bounded LRU in-process cache for py2opsin lookups to keep CPU overhead negligible
_OPSIN_CACHE_MAX_SIZE = 4096
_OPSIN_CACHE: OrderedDict[tuple[str, bool], Optional[str]] = OrderedDict()
_OPSIN_CACHE_LOCK = threading.Lock()
_OPSIN_SEMAPHORE = threading.Semaphore(2)
_OPSIN_UNAVAILABLE_WARNED = False
_OPSIN_AVAILABLE_LOGGED = False
_OPSIN_WARN_LOCK = threading.Lock()


def _warn_opsin_unavailable_once(reason: str) -> None:
    global _OPSIN_UNAVAILABLE_WARNED
    with _OPSIN_WARN_LOCK:
        if not _OPSIN_UNAVAILABLE_WARNED:
            _OPSIN_UNAVAILABLE_WARNED = True
            logger.warning(
                f"py2opsin IUPAC oracle unavailable ({reason}); IUPAC and substituent checks "
                "skipped."
            )


def _ensure_java_in_path() -> Optional[str]:
    """Ensure portable JRE java executable is discoverable on PATH."""
    from ae.core.schema.domain_tools.opsin_runner import ensure_java_in_path

    return ensure_java_in_path(which_fn=shutil.which, home_fn=Path.home)


def _log_opsin_availability_once() -> bool:
    (
        "Log py2opsin/java availability once per process without triggering py2opsin import "
        "warnings."
    )
    global _OPSIN_AVAILABLE_LOGGED
    java_path = _ensure_java_in_path()
    if not java_path:
        _warn_opsin_unavailable_once("java binary not found in PATH")
        return False
    has_py2opsin = "py2opsin" in sys.modules
    if not has_py2opsin:
        try:
            has_py2opsin = importlib.util.find_spec("py2opsin") is not None
        except ValueError:
            has_py2opsin = "py2opsin" in sys.modules
    if not has_py2opsin:
        _warn_opsin_unavailable_once("py2opsin package is not installed")
        return False
    with _OPSIN_WARN_LOCK:
        if not _OPSIN_AVAILABLE_LOGGED:
            _OPSIN_AVAILABLE_LOGGED = True
            logger.info("py2opsin IUPAC oracle available (java=%s)", java_path)
    return True


@dataclass
class OracleFinding:
    """Verification outcome for a single chemical entity."""

    label: str
    provenance_status: ProvenanceStatus = "unverified_valid"
    passed: bool = True
    reasons: list[str] = field(default_factory=list)
    expected_iupac: Optional[str] = None
    expected_formula: Optional[str] = None
    expected_formulas: list[str] = field(default_factory=list)
    expected_adduct_context: str = ""
    expected_inchi_key: Optional[str] = None
    predicted_inchi_key: Optional[str] = None
    expected_smiles: Optional[str] = None
    expected_substructure_smiles: list[str] = field(default_factory=list)
    expected_substructure_names: list[str] = field(default_factory=list)
    expected_member_iupac: list[str] = field(default_factory=list)
    expected_member_smiles: list[str] = field(default_factory=list)
    connectivity_conflict: bool = False


def _clean_latex_chemical_text(text: str) -> str:
    (
        "Normalize LaTeX/HTML/Markdown formatting inside chemical names and formulas, preserving "
        "newlines."
    )
    cleaned = text.translate(_SUBSCRIPT_TRANSLATION)
    cleaned = re.sub(r"</?(?:sub|sup)\b[^>]*>", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\\(?:text|mathbf|mathrm|rm)\{([^}]*)\}", r"\1", cleaned)
    cleaned = re.sub(r"\\rm\b\s*", "", cleaned)
    cleaned = cleaned.replace("$", "").replace("*", "")
    cleaned = re.sub(r"_\{(\d+)\}", r"\1", cleaned)
    cleaned = re.sub(r"_(\d+)", r"\1", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


_COMP_LEADING_COEFF_RE = re.compile(r"^(?:([nxy])\s*|(\d+(?:\.\d+)?)\s*)?(?=[A-Z(\[])")
_FORMULA_DOT_SPLIT_RE = re.compile(
    r"[·•・*]|(?<![\s·•・*.]\d)\.(?=(?:[nxy]\s*)?(?:\d+(?:\.\d+)?\s*)?[A-Z(\[])"
)
# Trailing formal charge markers in RDKit (`+`, `-`, `+2`, `-2`) or prose (`2+`, `^2+`, `^{2+}`)
# forms; bare `\d+[+-]` requires a delimiter (`\s`, `^`, `]`, `)`) so `C2H9N2+` does not strip `2`.
_TRAILING_CHARGE_RE = re.compile(
    r"(?:\s*\^\s*\{\s*(?:\d+[+-]|[+-]\d+|[+-])\s*\}"
    r"|\s*\^\s*(?:\d+[+-]|[+-]\d+|[+-])"
    r"|\s+\d+[+-]"
    r"|(?<=[\]\)])\s*\d+[+-]"
    r"|\s*[+-]\d+"
    r"|\s*[+-])$"
)


def _strip_trailing_charge(text: str) -> str:
    """Remove trailing formal charge markers while preserving element stoichiometry digits."""
    return _TRAILING_CHARGE_RE.sub("", text).strip()


def _parse_single_component_counts(comp: str) -> dict[str, int]:
    """Parse a single formula component (supporting nested (...) and [...] multipliers)."""
    text = comp.strip()
    if not text:
        return {}
    text = _strip_trailing_charge(text)
    text = re.sub(r"\s+", "", text)
    if not text:
        return {}

    stack: list[tuple[Optional[str], dict[str, int]]] = [(None, {})]
    i = 0
    n = len(text)
    pairs = {"(": ")", "[": "]"}

    while i < n:
        ch = text[i]
        if ch in pairs:
            stack.append((pairs[ch], {}))
            i += 1
        elif ch in (")", "]"):
            expected_close, group_counts = stack.pop()
            if expected_close != ch or not stack or not group_counts:
                return {}
            i += 1
            m_num = re.match(r"\d+", text[i:])
            mult = int(m_num.group(0)) if m_num else 1
            if m_num:
                i += len(m_num.group(0))
            parent_counts = stack[-1][1]
            for elem, cnt in group_counts.items():
                parent_counts[elem] = parent_counts.get(elem, 0) + cnt * mult
        elif ch.isupper():
            m_elem = re.match(r"([A-Z][a-z]?)(\d*)", text[i:])
            if not m_elem:
                return {}
            elem, num_str = m_elem.group(1), m_elem.group(2)
            if elem not in _VALID_ELEMENTS:
                return {}
            cnt = int(num_str) if num_str else 1
            cur_counts = stack[-1][1]
            cur_counts[elem] = cur_counts.get(elem, 0) + cnt
            i += len(m_elem.group(0))
        else:
            return {}

    if len(stack) != 1:
        return {}
    return stack[0][1]


def _parse_formula_components(
    formula: str,
) -> list[tuple[Optional[float], bool, dict[str, int], str]]:
    """Parse multi-component formula into (numeric_coeff, is_variable, element_counts, raw_comp)."""
    clean = _clean_latex_chemical_text(formula)
    if not clean:
        return []
    # Normalize whitespace around dot separators before splitting; strip charges per part
    # before compacting spaces so `C10H12O2 2+` keeps its whitespace boundary.
    clean = re.sub(r"\s*([·•・*])\s*", r"\1", clean)
    raw_parts = [p.strip() for p in _FORMULA_DOT_SPLIT_RE.split(clean) if p.strip()]
    if not raw_parts:
        return []

    parsed: list[tuple[Optional[float], bool, dict[str, int], str]] = []
    for raw_part in raw_parts:
        part = re.sub(r"\s+", "", _strip_trailing_charge(raw_part))
        if not part:
            return []
        m = _COMP_LEADING_COEFF_RE.match(part)
        if m is None:
            return []
        var_tok, num_tok = m.group(1), m.group(2)
        body = part[m.end() :]
        comp_counts = _parse_single_component_counts(body)
        if not comp_counts:
            return []
        if var_tok:
            parsed.append((None, True, comp_counts, part))
        elif num_tok:
            coeff = float(num_tok)
            if coeff <= 0:
                return []
            parsed.append((coeff, False, comp_counts, part))
        else:
            parsed.append((1.0, False, comp_counts, part))
    return parsed


def parse_formula_counts(formula: str) -> dict[str, int]:
    """Parse a chemical formula string into integer element counts."""
    clean = _clean_latex_chemical_text(formula)
    clean_no_charge = _strip_trailing_charge(clean)
    clean_simple = re.sub(r"[^A-Za-z0-9]", "", clean_no_charge)
    if clean_simple and _FORMULA_FULL_RE.match(clean_simple) and not any(
        sep in clean for sep in ("·", "•", "・", "*", "(", ")", "[", "]", ".")
    ):
        counts: dict[str, int] = {}
        for elem, num_str in _FORMULA_ELEMENT_RE.findall(clean_simple):
            if not elem or elem not in _VALID_ELEMENTS:
                return {}
            counts[elem] = counts.get(elem, 0) + (int(num_str) if num_str else 1)
        return counts

    components = _parse_formula_components(formula)
    if not components:
        return {}
    total: dict[str, int] = {}
    for coeff, is_var, comp_counts, _ in components:
        if is_var or coeff is None or abs(coeff - round(coeff)) > 1e-9:
            return {}
        int_coeff = int(round(coeff))
        for elem, cnt in comp_counts.items():
            total[elem] = total.get(elem, 0) + cnt * int_coeff
    return total


def _extract_adducts(text: str) -> set[str]:
    """Extract normalized HRMS/ESI-MS adduct ion keys from text."""
    if not text:
        return set()
    cleaned = _clean_latex_chemical_text(text)
    adducts: set[str] = set()
    for match in _ADDUCT_SUFFIX_RE.finditer(cleaned):
        token = next((g for g in match.groups() if g), None)
        if token:
            adducts.add(re.sub(r"\s+", "", token).upper())
    return adducts


def _formula_counts_match(
    pred_counts: dict[str, int],
    exp_counts: dict[str, int],
    *,
    h_tolerance: int = 1,
) -> bool:
    """Compare element counts allowing +/- h_tolerance H difference (default 1 for [M+H]+)."""
    pred_heavy = {k: v for k, v in pred_counts.items() if k != "H"}
    exp_heavy = {k: v for k, v in exp_counts.items() if k != "H"}
    if pred_heavy != exp_heavy:
        return False
    h_diff = abs(pred_counts.get("H", 0) - exp_counts.get("H", 0))
    return h_diff <= h_tolerance


def _extract_metal_symbol(metal: Optional[str]) -> Optional[str]:
    if not metal or not isinstance(metal, str):
        return None
    m = re.search(r"([A-Z][a-z]?)", metal.strip())
    if m and m.group(1) in _VALID_ELEMENTS:
        return m.group(1)
    return None


def _matches_with_adducts(
    pred_counts: dict[str, int],
    exp_counts: dict[str, int],
    adducts: set[str],
    *,
    h_tolerance: int = 1,
) -> bool:
    if _formula_counts_match(pred_counts, exp_counts, h_tolerance=h_tolerance):
        return True
    for adduct in adducts:
        adjusted = dict(exp_counts)
        if adduct == "NA" and adjusted.get("Na", 0) >= 1:
            adjusted["Na"] -= 1
            if adjusted["Na"] == 0:
                del adjusted["Na"]
        elif adduct == "K" and adjusted.get("K", 0) >= 1:
            adjusted["K"] -= 1
            if adjusted["K"] == 0:
                del adjusted["K"]
        elif adduct == "NH4" and adjusted.get("N", 0) >= 1 and adjusted.get("H", 0) >= 4:
            adjusted["N"] -= 1
            if adjusted["N"] == 0:
                del adjusted["N"]
            adjusted["H"] -= 4
            if adjusted["H"] == 0:
                del adjusted["H"]
        elif adduct == "CL" and adjusted.get("Cl", 0) >= 1:
            adjusted["Cl"] -= 1
            if adjusted["Cl"] == 0:
                del adjusted["Cl"]
        elif (
            adduct == "HCOO"
            and adjusted.get("C", 0) >= 1
            and adjusted.get("H", 0) >= 1
            and adjusted.get("O", 0) >= 2
        ):
            for elem, n in (("C", 1), ("H", 1), ("O", 2)):
                adjusted[elem] -= n
                if adjusted[elem] == 0:
                    del adjusted[elem]
        elif adduct == "2H" and adjusted.get("H", 0) >= 2:
            adjusted["H"] -= 2
            if adjusted["H"] == 0:
                del adjusted["H"]
        elif adduct == "H-H2O":
            adjusted["H"] = adjusted.get("H", 0) + 1
            adjusted["O"] = adjusted.get("O", 0) + 1
        else:
            continue
        if _formula_counts_match(pred_counts, adjusted, h_tolerance=h_tolerance):
            return True
    return False


def _matches_variable_component(
    pred_counts: dict[str, int],
    base_counts: dict[str, int],
    var_comp_counts: dict[str, int],
) -> bool:
    """True if pred_counts == base_counts + k * var_comp_counts (+/-1 H) for integer k >= 0."""
    # Determine candidate non-negative integer k from any heavy atom in var_comp_counts
    heavy_var = {e: c for e, c in var_comp_counts.items() if e != "H" and c > 0}
    if not heavy_var:
        return False
    probe_elem, probe_cnt = next(iter(heavy_var.items()))
    diff_probe = pred_counts.get(probe_elem, 0) - base_counts.get(probe_elem, 0)
    if diff_probe < 0 or diff_probe % probe_cnt != 0:
        return False
    k = diff_probe // probe_cnt
    candidate = dict(base_counts)
    for elem, cnt in var_comp_counts.items():
        candidate[elem] = candidate.get(elem, 0) + k * cnt
    return _formula_counts_match(pred_counts, candidate)


def formulas_compatible(
    predicted_formula: str,
    expected_formula: str,
    *,
    context: str = "",
    metal: Optional[str] = None,
) -> bool:
    """Compare predicted formula against prose formula (hydrates, salts, adducts, metals)."""
    pred_counts = parse_formula_counts(predicted_formula)
    if not pred_counts:
        return False

    if not expected_formula or not str(expected_formula).strip():
        return True

    exp_cleaned = _ADDUCT_SUFFIX_RE.sub(" ", _clean_latex_chemical_text(expected_formula))
    exp_components = _parse_formula_components(exp_cleaned)
    if not exp_components:
        return False

    adducts = _extract_adducts(f"{expected_formula}\n{context}")

    # Primary component (parent molecule/complex)
    base_coeff, base_is_var, base_raw_counts, _ = exp_components[0]
    if base_is_var or base_coeff is None or abs(base_coeff - round(base_coeff)) > 1e-9:
        return False
    base_mult = int(round(base_coeff))
    base_counts = {e: c * base_mult for e, c in base_raw_counts.items()}

    # Build exact candidate count dicts: base alone + subsets of fixed integer trailing components
    candidate_counts: list[dict[str, int]] = [base_counts]
    fixed_extras: list[dict[str, int]] = []
    var_extras: list[dict[str, int]] = []
    for coeff, is_var, comp_counts, _ in exp_components[1:]:
        if is_var or coeff is None:
            var_extras.append(comp_counts)
        elif abs(coeff - round(coeff)) <= 1e-9:
            int_c = int(round(coeff))
            fixed_extras.append({e: c * int_c for e, c in comp_counts.items()})

    for extra in fixed_extras:
        new_cands: list[dict[str, int]] = []
        for existing in candidate_counts:
            combined = dict(existing)
            for e, cnt in extra.items():
                combined[e] = combined.get(e, 0) + cnt
            new_cands.append(combined)
        candidate_counts.extend(new_cands)

    for exp_cand in candidate_counts:
        if _matches_with_adducts(pred_counts, exp_cand, adducts):
            return True

    for var_comp in var_extras:
        for exp_cand in candidate_counts:
            if _matches_variable_component(pred_counts, exp_cand, var_comp):
                return True

    # Optional metal column fallback: ligand-only SMILES vs metal-complex prose formula
    metal_sym = _extract_metal_symbol(metal)
    if metal_sym and metal_sym not in pred_counts:
        pred_with_metal = dict(pred_counts)
        pred_with_metal[metal_sym] = 1
        for exp_cand in candidate_counts:
            if _matches_with_adducts(pred_with_metal, exp_cand, adducts, h_tolerance=4):
                return True

    return False


def _parse_oracle_mol_with_error(
    smiles: str,
    *,
    allow_coordination_complexes: bool = False,
) -> tuple[Optional[Any], Optional[str]]:
    """Parse SMILES into an RDKit Mol, preserving the validator error message."""
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    s = str(smiles or "").strip()
    if not s:
        return None, None
    with RDKIT_CAPTURE_LOCK:
        mol, error = _parse_smiles_mol(
            s,
            allow_dummy_atoms=True,
            allow_fragments=True,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    return mol, error


def _parse_oracle_mol(smiles: str, *, allow_coordination_complexes: bool = False) -> Any:
    """Parse SMILES into an RDKit Mol, with partial-sanitization coordination fallback."""
    mol, _ = _parse_oracle_mol_with_error(
        smiles,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    return mol


def smiles_formula_compatible(
    smiles: str,
    expected_formula: str,
    *,
    context: str = "",
    metal: Optional[str] = None,
    allow_coordination_complexes: bool = False,
) -> bool:
    """Compute molecular formula from SMILES and check compatibility against expected_formula."""
    mol = _parse_oracle_mol(smiles, allow_coordination_complexes=allow_coordination_complexes)
    if mol is None:
        return False
    from rdkit.Chem import rdMolDescriptors

    with RDKIT_CAPTURE_LOCK:
        pred_formula = rdMolDescriptors.CalcMolFormula(mol)
    return formulas_compatible(pred_formula, expected_formula, context=context, metal=metal)


def _radical_pattern(rad_mol: Any):
    """Stereo-stripped SMARTS pattern for a radical/substituent (wildcard atom -> any non-H)."""
    from rdkit import Chem

    with RDKIT_CAPTURE_LOCK:
        stripped = Chem.Mol(rad_mol)
        Chem.RemoveStereochemistry(stripped)
        return Chem.MolFromSmarts(Chem.MolToSmarts(stripped).replace("[#0]", "[!#1]"))


def _normalize_dative_to_single(mol: Any) -> Any:
    """Return a copy of mol with dative bonds normalized to single bonds for graph comparison."""
    from rdkit import Chem

    with RDKIT_CAPTURE_LOCK:
        dative_types = {
            getattr(Chem.BondType, name, None)
            for name in ("DATIVE", "DATIVEL", "DATIVER", "DATIVEONE")
        }
        dative_types.discard(None)
        rw = Chem.RWMol(mol)
        changed = False
        for bond in rw.GetBonds():
            if bond.GetBondType() in dative_types:
                bond.SetBondType(Chem.BondType.SINGLE)
                changed = True
        if not changed:
            return rw.GetMol()
        out = rw.GetMol()
        try:
            out.UpdatePropertyCache(strict=False)
        except Exception:
            pass
        return out


def same_connectivity(mol_a: Any, mol_b: Any) -> bool:
    """True when two molecules share graph connectivity (tautomer/stereo-invariant).

    Checks InChIKey[:14] first, falling back to stereo-stripped canonical SMILES,
    dative-normalized canonical SMILES, and bidirectional SMARTS matching when InChIKey
    is unavailable (e.g., dummy-atom radicals or coordination/metal complexes).
    """
    from rdkit import Chem

    if mol_a is None or mol_b is None:
        return False

    with RDKIT_CAPTURE_LOCK:
        ik_a = ""
        ik_b = ""
        try:
            ik_a = Chem.MolToInchiKey(mol_a) or ""
            ik_b = Chem.MolToInchiKey(mol_b) or ""
        except Exception:
            ik_a = ""
            ik_b = ""

        if len(ik_a) >= 14 and len(ik_b) >= 14:
            return ik_a[:14] == ik_b[:14]

        has_dummy = any(
            atom.GetAtomicNum() == 0
            for m in (mol_a, mol_b)
            for atom in m.GetAtoms()
        )
        if not has_dummy:
            try:
                smi_a = Chem.MolToSmiles(mol_a, isomericSmiles=False, canonical=True)
                smi_b = Chem.MolToSmiles(mol_b, isomericSmiles=False, canonical=True)
                if smi_a and smi_a == smi_b:
                    return True
            except Exception:
                pass
            try:
                norm_a = _normalize_dative_to_single(mol_a)
                norm_b = _normalize_dative_to_single(mol_b)
                smi_a = Chem.MolToSmiles(norm_a, isomericSmiles=False, canonical=True)
                smi_b = Chem.MolToSmiles(norm_b, isomericSmiles=False, canonical=True)
                if smi_a and smi_a == smi_b:
                    return True
                if norm_a.HasSubstructMatch(norm_b) and norm_b.HasSubstructMatch(norm_a):
                    return True
            except Exception:
                pass

        with RDKIT_CAPTURE_LOCK:
            pat_a, pat_b = _radical_pattern(mol_a), _radical_pattern(mol_b)
            if pat_a is None or pat_b is None:
                return False
            return bool(mol_a.HasSubstructMatch(pat_b) and mol_b.HasSubstructMatch(pat_a))


def _finding_expected_formulas(finding: OracleFinding) -> list[str]:
    if finding.expected_formulas:
        return list(finding.expected_formulas)
    if finding.expected_formula:
        return [finding.expected_formula]
    return []


def _normalize_dummy_token(token: str) -> Optional[str]:
    """Normalize '[*:1]' or '[1*]' dummy-atom tokens to '[*:1]'."""
    m = _MARKUSH_DUMMY_TOKEN_RE.fullmatch((token or "").strip())
    if not m:
        return None
    idx = m.group(1) or m.group(2)
    return f"[*:{int(idx)}]"


def _extract_smiles_dummy_tokens(smiles: str) -> list[str]:
    """Return sorted unique normalized dummy tokens present in a SMILES string."""
    found: set[str] = set()
    for m in _MARKUSH_DUMMY_TOKEN_RE.finditer(smiles or ""):
        idx = m.group(1) or m.group(2)
        if idx:
            found.add(f"[*:{int(idx)}]")
    return sorted(found, key=lambda tok: int(tok[3:-1]))


def validate_markush_attachments(smiles: str, attachment_points: list[Any]) -> list[str]:
    (
        "Verify bijection between SMILES dummy atoms and attachment_points with non-empty "
        "variables."
    )
    smiles_dummies = _extract_smiles_dummy_tokens(smiles)
    smiles_set = set(smiles_dummies)
    aps = list(attachment_points or [])
    violations: list[str] = []

    if smiles_set and not aps:
        violations.append(
            f"Markush SMILES has dummy atom(s) {', '.join(smiles_dummies)} but attachment_points "
            "is empty"
        )
        return violations

    ap_set: set[str] = set()
    seen_duplicates: set[str] = set()
    for ap in aps:
        raw_ph = (
            ap.get("placeholder", "")
            if isinstance(ap, dict)
            else getattr(ap, "placeholder", "")
        )
        raw_var = (
            ap.get("variable", "")
            if isinstance(ap, dict)
            else getattr(ap, "variable", "")
        )
        ph_str = str(raw_ph or "").strip()
        var_str = str(raw_var or "").strip()
        norm_ph = _normalize_dummy_token(ph_str)
        if norm_ph is None:
            violations.append(
                f"invalid attachment_points placeholder {ph_str!r}; expected '[*:n]'"
            )
            continue
        if norm_ph in ap_set:
            if norm_ph not in seen_duplicates:
                seen_duplicates.add(norm_ph)
                violations.append(f"duplicate attachment_points entry for {norm_ph}")
        else:
            ap_set.add(norm_ph)
        if not var_str:
            violations.append(f"attachment_points entry for {norm_ph} has empty variable label")

    missing = sorted(smiles_set - ap_set, key=lambda tok: int(tok[3:-1]))
    if missing:
        violations.append(
            f"missing attachment_points mapping for dummy atom(s): {', '.join(missing)}"
        )
    extra = sorted(ap_set - smiles_set, key=lambda tok: int(tok[3:-1]))
    if extra:
        violations.append(
            f"extra attachment_points mapping not present in SMILES: {', '.join(extra)}"
        )
    return violations


_RANGE_NUM_RE = re.compile(r"(?<!\d)(\d{1,4})\s*[–\-—]\s*(\d{1,4})(?!\d)")
_RANGE_ALPHA_FULL_RE = re.compile(r"\b(\d{1,4})([a-z])\s*[–\-—]\s*\1([a-z])\b", re.IGNORECASE)
_RANGE_ALPHA_SHORT_RE = re.compile(r"\b(\d{1,4})([a-z])\s*[–\-—]\s*([a-z])\b", re.IGNORECASE)
_SINGLE_COMPOUND_TOKEN_RE = re.compile(r"\b(\d{1,4}[a-z]?)\b", re.IGNORECASE)


def expand_label_range(label: str) -> list[str]:
    """Expand numeric ('37-39', '13–27') and alphanumeric ('5a-5d', 'Cmpd 2a-2l') label ranges."""
    raw = str(label or "").strip()
    if not raw:
        return []

    expanded: list[str] = []

    def _add(tok: str) -> None:
        if tok and tok not in expanded and len(expanded) < _MAX_LABEL_RANGE_EXPANSION:
            expanded.append(tok)

    # Track character spans consumed by ranges so endpoint tokens aren't duplicated out of order
    consumed_spans: list[tuple[int, int]] = []

    for pat, mode in (
        (_RANGE_ALPHA_FULL_RE, "alpha"),
        (_RANGE_ALPHA_SHORT_RE, "alpha"),
        (_RANGE_NUM_RE, "num"),
    ):
        for m in pat.finditer(raw):
            span = m.span()
            if any(not (span[1] <= s0 or span[0] >= s1) for s0, s1 in consumed_spans):
                continue
            if mode == "alpha":
                prefix = m.group(1)
                c1, c2 = m.group(2).lower(), m.group(3).lower()
                count = ord(c2) - ord(c1) + 1
                if 1 <= count <= _MAX_LABEL_RANGE_EXPANSION:
                    consumed_spans.append(span)
                    for code in range(ord(c1), ord(c2) + 1):
                        _add(f"{prefix}{chr(code)}")
            else:
                start_num, end_num = int(m.group(1)), int(m.group(2))
                count = end_num - start_num + 1
                if 1 <= start_num <= end_num and count <= _MAX_LABEL_RANGE_EXPANSION:
                    consumed_spans.append(span)
                    for n in range(start_num, end_num + 1):
                        _add(str(n))

    for m in _SINGLE_COMPOUND_TOKEN_RE.finditer(raw):
        span = m.span()
        if any(not (span[1] <= s0 or span[0] >= s1) for s0, s1 in consumed_spans):
            continue
        _add(m.group(1))

    if not expanded:
        return [raw]
    return expanded[:_MAX_LABEL_RANGE_EXPANSION]


def build_markush_core_smarts(
    scaffold_smiles: str,
    *,
    allow_coordination_complexes: bool = False,
) -> Optional[Any]:
    """Build a stereo-stripped RDKit SMARTS query for a Markush scaffold core.

    - Removes stereochemistry.
    - Removes terminal dummy atoms (atomic_num == 0 and degree <= 1) so optional R=H
      or floating ring-variable bonds do not cause false negatives.
    - Retains intraring/bridging dummy atoms (atomic_num == 0 and degree >= 2) as wildcard '*'.
    """
    from rdkit import Chem

    if not scaffold_smiles or not isinstance(scaffold_smiles, str):
        return None
    with RDKIT_CAPTURE_LOCK:
        mol = _parse_oracle_mol(
            scaffold_smiles,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if mol is None:
            return None
        Chem.RemoveStereochemistry(mol)
        rw = Chem.RWMol(mol)
        for atom in rw.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetAtomMapNum(0)
                atom.SetIsotope(0)
        to_remove = sorted(
            (
                atom.GetIdx()
                for atom in rw.GetAtoms()
                if atom.GetAtomicNum() == 0 and atom.GetDegree() <= 1
            ),
            reverse=True,
        )
        for idx in to_remove:
            rw.RemoveAtom(idx)
        core = rw.GetMol()
        if core.GetNumAtoms() == 0:
            return None
        smarts = Chem.MolToSmarts(core)
        if not smarts:
            return None
        smarts = re.sub(r"\[#0(?::\d+)?\]", "*", smarts)
        return Chem.MolFromSmarts(smarts)


def _markush_core_violations(
    scaffold_smiles: str,
    finding: OracleFinding,
    *,
    allow_coordination_complexes: bool = False,
) -> list[str]:
    """Check core(S) ⊆ M_k against resolved prose series members in finding."""
    if not finding.expected_member_smiles:
        return []
    core_mol = build_markush_core_smarts(
        scaffold_smiles,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    if core_mol is None:
        return []

    valid_members: list[Any] = []
    for m_smi in finding.expected_member_smiles:
        m_mol = _parse_oracle_mol(
            m_smi,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if m_mol is not None:
            valid_members.append(m_mol)
    if not valid_members:
        return []

    with RDKIT_CAPTURE_LOCK:
        matched = sum(1 for m_mol in valid_members if m_mol.HasSubstructMatch(core_mol))
    if matched == 0 or (len(valid_members) >= 3 and matched * 2 < len(valid_members)):
        example_name = (
            finding.expected_member_iupac[0]
            if finding.expected_member_iupac
            else finding.expected_member_smiles[0]
        )
        return [
            f"Markush core scaffold mismatch: core(S) matched {matched}/{len(valid_members)} "
            f"resolved series member(s) (e.g. '{example_name}')"
        ]
    return []


def substructure_violations(
    mol: Any,
    finding: OracleFinding,
    *,
    attachment_points: Optional[list[Any]] = None,
    allow_coordination_complexes: bool = False,
) -> list[str]:
    """Deterministic prose-only constraint check for a candidate structure.

    Gates correction acceptance on evidence present in the article (formula cues,
    substituent motifs, resolved IUPAC name, Markush attachment/core checks).
    ChEMBL quality checks are deliberately excluded: they are not prose constraints.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    if mol is None:
        return ["candidate is not RDKit-parsable"]
    with RDKIT_CAPTURE_LOCK:
        cand_smiles = Chem.MolToSmiles(mol)
        if _is_markush_smiles(cand_smiles):
            violations: list[str] = []
            if attachment_points is not None:
                violations.extend(validate_markush_attachments(cand_smiles, attachment_points))
            violations.extend(
                _markush_core_violations(
                    cand_smiles,
                    finding,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
            )
            return violations

        violations = []

        candidate_formulas = _finding_expected_formulas(finding)
        if candidate_formulas:
            pred_f = rdMolDescriptors.CalcMolFormula(mol)
            if not any(
                formulas_compatible(
                    pred_f,
                    exp_f,
                    context=finding.expected_adduct_context,
                )
                for exp_f in candidate_formulas
            ):
                expected_desc = " or ".join(candidate_formulas)
                violations.append(
                    f"formula '{pred_f}' incompatible with prose '{expected_desc}'"
                )

        for sub_name, rad_smi in zip(
            finding.expected_substructure_names,
            finding.expected_substructure_smiles,
            strict=True,
        ):
            rad_mol = Chem.MolFromSmiles(rad_smi)
            if rad_mol is None:
                continue
            pat = _radical_pattern(rad_mol)
            if pat is not None and not mol.HasSubstructMatch(pat):
                violations.append(f"missing prose substructure '{sub_name}' ({rad_smi})")

        if finding.expected_smiles:
            try:
                pred_ik = Chem.MolToInchiKey(mol)
            except Exception:
                pred_ik = ""
            check_connectivity = False
            if finding.expected_inchi_key and pred_ik:
                if (
                    pred_ik != finding.expected_inchi_key
                    and pred_ik[:14] != finding.expected_inchi_key[:14]
                ):
                    check_connectivity = True
            else:
                check_connectivity = True
            if check_connectivity:
                exp_mol = _parse_oracle_mol(
                    finding.expected_smiles,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
                if exp_mol is None or not same_connectivity(mol, exp_mol):
                    violations.append(
                        f"connectivity differs from prose name '{finding.expected_iupac}'"
                    )

        return violations


def _invoke_py2opsin_with_timeout(
    py2opsin_fn: Any,
    names: list[str],
    *,
    wildcard_radicals: bool,
    tmp_fpath: str,
    timeout_s: float,
    semaphore: Optional[Any] = None,
) -> Any:
    """Delegate py2opsin execution to the shared domain opsin runner."""
    from ae.core.schema.domain_tools.opsin_runner import invoke_py2opsin_with_timeout

    try:
        return invoke_py2opsin_with_timeout(
            py2opsin_fn,
            names,
            tmp_fpath=tmp_fpath,
            timeout_s=timeout_s,
            wildcard_radicals=wildcard_radicals,
            semaphore=semaphore,
        )
    except TimeoutError as exc:
        raise TimeoutError(f"py2opsin oracle timed out after {timeout_s:.1f}s") from exc


def _resolve_iupac_via_opsin(
    names: list[str],
    *,
    wildcard_radicals: bool = False,
    timeout_s: float = _OPSIN_TIMEOUT_S,
) -> dict[str, Optional[str]]:
    (
        "Resolve IUPAC names or radical substituents via local py2opsin with thread-safe LRU "
        "caching."
    )
    if not names:
        return {}

    from ae.core.schema.domain_tools.opsin_runner import resolve_names_via_py2opsin

    keys_and_names = [((name, wildcard_radicals), name) for name in names]

    def _invoke_adapter(
        py2opsin_fn: Any,
        uncached_names: list[str],
        tmp_fpath: str,
        t_s: float,
        *,
        semaphore: Optional[Any] = None,
    ) -> Any:
        return _invoke_py2opsin_with_timeout(
            py2opsin_fn,
            uncached_names,
            wildcard_radicals=wildcard_radicals,
            tmp_fpath=tmp_fpath,
            timeout_s=t_s,
            semaphore=semaphore,
        )

    batch = resolve_names_via_py2opsin(
        keys_and_names,
        cache=_OPSIN_CACHE,
        cache_lock=_OPSIN_CACHE_LOCK,
        max_cache_size=_OPSIN_CACHE_MAX_SIZE,
        cache_none_on_miss=True,
        timeout_s=timeout_s,
        semaphore=_OPSIN_SEMAPHORE,
        wildcard_radicals=wildcard_radicals,
        which_fn=shutil.which,
        tmp_prefix="ae_oracle_opsin_",
        ensure_java_fn=_ensure_java_in_path,
        invoke_fn=_invoke_adapter,
    )

    if batch.unavailable_reason:
        _warn_opsin_unavailable_once(batch.unavailable_reason)
    if batch.io_errors:
        sample_err = next(iter(batch.io_errors.values()))
        if "timed out" in sample_err.lower():
            logger.warning(f"py2opsin oracle lookup timed out: {sample_err}")
        else:
            logger.debug(f"py2opsin oracle lookup failed: {sample_err}")

    results: dict[str, Optional[str]] = {}
    for name in names:
        key = (name, wildcard_radicals)
        if key in batch.cached_hits:
            results[name] = batch.cached_hits[key]
        elif key in batch.fresh_results:
            results[name] = batch.fresh_results[key]
        else:
            results[name] = None
    return results


def _extract_iupac_suffix_fallback(name: str) -> Optional[str]:
    """Return suffix after the last ' of ' or ': ' when a heading includes lead-in prose."""
    raw = str(name or "").strip()
    if not raw:
        return None
    lower = raw.lower()
    idx_of = lower.rfind(" of ")
    idx_colon = raw.rfind(": ")
    best_split = -1
    if idx_of >= 0:
        best_split = max(best_split, idx_of + 4)
    if idx_colon >= 0:
        best_split = max(best_split, idx_colon + 2)
    if best_split <= 0 or best_split >= len(raw):
        return None
    suffix = raw[best_split:].strip(" .:")
    if len(suffix) >= 12 and ("-" in suffix or "(" in suffix) and suffix != raw:
        return suffix
    return None


def _resolve_iupac_names_with_fallback(names: list[str]) -> dict[str, tuple[str, str]]:
    """Resolve IUPAC names via py2opsin, retrying suffix after last ' of ' / ': ' on miss."""
    if not names:
        return {}
    primary_map = _resolve_iupac_via_opsin(names, wildcard_radicals=False)
    resolved: dict[str, tuple[str, str]] = {}
    fallback_candidates: dict[str, str] = {}
    fallback_list: list[str] = []

    for nm in names:
        smi = primary_map.get(nm)
        if smi:
            resolved[nm] = (nm, smi)
        else:
            suf = _extract_iupac_suffix_fallback(nm)
            if suf:
                fallback_candidates[nm] = suf
                if suf not in fallback_list:
                    fallback_list.append(suf)

    if fallback_list:
        fallback_map = _resolve_iupac_via_opsin(fallback_list, wildcard_radicals=False)
        for nm, suf in fallback_candidates.items():
            smi = fallback_map.get(suf)
            if smi:
                resolved[nm] = (suf, smi)

    return resolved


def _is_macrocycle(mol: Any, min_ring_size: int = 12) -> bool:
    """True when the molecule contains at least one ring of >= min_ring_size atoms."""
    try:
        ring_info = mol.GetRingInfo()
        return any(len(ring) >= min_ring_size for ring in ring_info.AtomRings())
    except Exception:
        return False


def _has_carbene_center(mol: Any) -> bool:
    """True when the molecule contains a divalent/monovalent carbon radical center."""
    try:
        for atom in mol.GetAtoms():
            if (
                atom.GetSymbol() == "C"
                and atom.GetNumRadicalElectrons() > 0
                and atom.GetTotalDegree() <= 2
            ):
                return True
    except Exception:
        return False
    return False


def _is_coordination_chembl_artifact(
    mol: Any,
    msg_lower: str,
    *,
    allow_coordination_complexes: bool = False,
    generated_2d_layout: bool = False,
) -> bool:
    """Return True for ChEMBL findings that are expected artifacts of coordination graphs."""
    if not allow_coordination_complexes:
        return False
    if not _is_coordination_mol(mol):
        return False
    msg_lower = str(msg_lower).lower()
    if (
        "inchi: accepted unusual valence(s)" in msg_lower
        or "inchi: unknown element(s)" in msg_lower
    ):
        return True
    if _has_dative_bond(mol) and (
        "unrecognized bond type: 9" in msg_lower
        or "v3000 mol file" in msg_lower
        or "molecule has a bond with an illegal type" in msg_lower
    ):
        return True
    if "molecule has a radical that is not found in the known list" in msg_lower:
        radicals = [
            atom for atom in mol.GetAtoms() if atom.GetNumRadicalElectrons() > 0
        ]
        if radicals and all(
            _is_metal_atom(atom)
            or any(_is_metal_atom(nbr) for nbr in atom.GetNeighbors())
            for atom in radicals
        ):
            return True
    if generated_2d_layout and (
        "crossed bond in a ring" in msg_lower
        or "two (or more) atoms with exactly the same coordinates" in msg_lower
    ):
        return True
    return False


def check_chembl_structure_detailed(
    mol: Any,
    *,
    severity_threshold: int = 5,
    exempt_macrocycles: bool = False,
    exempt_carbenes: bool = False,
    allow_coordination_complexes: bool = False,
) -> list[tuple[int, str]]:
    """Run ChEMBL structure pipeline checker on an RDKit Mol and return filtered pairs."""
    try:
        from chembl_structure_pipeline import checker
        from rdkit import Chem

        with RDKIT_CAPTURE_LOCK:
            try:
                generated_2d_layout = mol.GetNumConformers() == 0
            except Exception:
                generated_2d_layout = False
            molblock = Chem.MolToMolBlock(mol)
            issues = checker.check_molblock(molblock)
            is_macro = exempt_macrocycles and _is_macrocycle(mol)
            has_carbene = exempt_carbenes and _has_carbene_center(mol)
            filtered: list[tuple[int, str]] = []
            for sev, msg in issues:
                sev_int = int(sev)
                if sev_int < severity_threshold:
                    continue
                msg_lower = str(msg).lower()
                if is_macro and ("crossed bond" in msg_lower or "macrocycl" in msg_lower):
                    continue
                if has_carbene and ("radical" in msg_lower or "carbene" in msg_lower):
                    continue
                if _is_coordination_chembl_artifact(
                    mol,
                    msg_lower,
                    allow_coordination_complexes=allow_coordination_complexes,
                    generated_2d_layout=generated_2d_layout,
                ):
                    continue
                filtered.append((sev_int, msg))
            return filtered
    except Exception as exc:
        logger.debug(f"ChEMBL structure check skipped/failed: {exc}")
        return []


def check_chembl_structure(
    mol: Any,
    *,
    severity_threshold: int = 5,
    exempt_macrocycles: bool = False,
    exempt_carbenes: bool = False,
    allow_coordination_complexes: bool = False,
) -> list[str]:
    """Run ChEMBL structure pipeline checker on an RDKit Mol and return severe issues."""
    if (
        severity_threshold == 5
        and not exempt_macrocycles
        and not exempt_carbenes
        and not allow_coordination_complexes
    ):
        return [msg for _, msg in check_chembl_structure_detailed(mol)]
    try:
        pairs = check_chembl_structure_detailed(
            mol,
            severity_threshold=severity_threshold,
            exempt_macrocycles=exempt_macrocycles,
            exempt_carbenes=exempt_carbenes,
            allow_coordination_complexes=allow_coordination_complexes,
        )
    except TypeError:
        pairs = check_chembl_structure_detailed(mol)
    return [msg for _, msg in pairs]


def _is_single_letter_label(lbl: str) -> bool:
    """True for bare alphabetic single-letter panel labels like A/B/C."""
    return len(lbl) == 1 and lbl.isalpha()


def _has_other_compound_ids(text: str, target_label: str) -> bool:
    """True if text explicitly references a compound label other than target_label."""
    norm_target = target_label.strip().lower()
    for m in _EXPLICIT_COMPOUND_ID_RE.finditer(text):
        cand = next((g for g in m.groups() if g), "")
        if cand and cand.strip().lower() != norm_target:
            return True
    for m in _EXPLICIT_PANEL_LABEL_RE.finditer(text):
        cand = next((g for g in m.groups() if g), "")
        if cand and cand.strip().lower() != norm_target:
            return True
    return False


def _clean_context_preserving_panel_bold(context: str) -> str:
    """Clean LaTeX/Markdown while keeping bold panel label anchors like ``**A**``."""
    bold_panel_re = re.compile(rf"\*\*\s*({_PANEL_LABEL_TOKEN})\s*\*\*")
    stashed: list[str] = []

    def _stash(match: re.Match[str]) -> str:
        stashed.append(match.group(1))
        return f"\x00{len(stashed) - 1}\x00"

    protected = bold_panel_re.sub(_stash, context)
    cleaned = _clean_latex_chemical_text(protected)
    for idx, lbl in enumerate(stashed):
        cleaned = cleaned.replace(f"\x00{idx}\x00", f"**{lbl}**")
    return cleaned


def _panel_split_context(clean_ctx: str) -> str:
    """Break composition-template paragraphs before bullet/panel marker entries."""
    text = re.sub(r"(?m)(?=^\s*[-*•]\s+)", "\n\n", clean_ctx)
    panel_marker = (
        rf"(?:\*{{1,2}}{_PANEL_LABEL_TOKEN}\*{{1,2}}"
        rf"|{_PANEL_LABEL_TOKEN})"
        r"\s*(?:=|—|–|-|:)"
    )
    text = re.sub(rf";\s*(?={panel_marker})", ";\n\n", text)
    text = re.sub(rf"(?m)(?=^\s*{panel_marker})", "\n\n", text)
    return text


def _visual_block_mentions_label(block: str, label: str) -> bool:
    """True when a visual block (content or id attribute) explicitly mentions ``label``."""
    esc_lbl = re.escape(label)
    standalone_re = re.compile(
        rf"(?m)^\s*\*{{0,2}}{esc_lbl}\*{{0,2}}\s*$"
    )
    id_values = " ".join(
        m.group(1).replace("_", " ").replace("-", " ")
        for m in re.finditer(r'\bid\s*=\s*["\']([^"\']*)["\']', block)
    )
    searchable = f"{block}\n{id_values}"
    return bool(
        re.search(_label_sentence_pattern(label), searchable)
        or standalone_re.search(searchable)
    )


def _label_sentence_pattern(lbl: str) -> str:
    """Regex for matching a compound label at sentence level (anchored for ambiguous IDs)."""
    esc_lbl = re.escape(lbl)
    if lbl.isdigit():
        return (
            rf"(?:\bCompound\s+{esc_lbl}\b|\bcompd\.?\s*{esc_lbl}\b"
            rf"|\({esc_lbl}\)|\b{esc_lbl}\b(?=\s*(?:,(?!\d)|which|had|with|showed|:)))"
        )
    if _is_single_letter_label(lbl):
        return (
            rf"(?i:\b(?:Compound|compd\.?|Complex|Ligand|Panel|Isomer|Derivative|Adduct))"
            rf"\s+{esc_lbl}\b"
            rf"|\({esc_lbl}\)|\*\*{esc_lbl}\*\*"
            rf"|(?i:\b(?:Figure|Fig\.?|Scheme|Table|Chart|Panel))"
            rf"\s*\d+[A-Za-z0-9.-]*\s*{esc_lbl}\b"
            rf"|(?i:\b(?:Figure|Fig\.?|Scheme|Table))\s*\d+{esc_lbl}\b"
            rf"|(?:^|[;\n])\s*[-*]?\s*\*{{0,2}}{esc_lbl}\*{{0,2}}\s*(?:[=—–:-])"
            rf"|\|\s*{esc_lbl}\s*\|"
        )
    return rf"(?:\b{esc_lbl}\b|\({esc_lbl}\))"


def extract_context_cues_for_labels(
    context: str,
    labels: list[str],
    *,
    allow_unanchored_fallback: bool = True,
) -> dict[str, dict[str, Any]]:
    (
        "Extract anchored Formula/HRMS, IUPAC names, and explicit substituent motifs per compound "
        "label."
    )
    cues: dict[str, dict[str, Any]] = {
        lbl: {"formulas": [], "adducts": [], "iupac_names": [], "substituents": []}
        for lbl in labels
    }
    if not context or not context.strip() or not labels:
        return cues

    clean_ctx = _panel_split_context(_clean_context_preserving_panel_bold(context))

    # 1. Full IUPAC headings/bold entries like "4.5.25. ...methanone (37)"
    for m in _IUPAC_HEADING_RE.finditer(clean_ctx):
        lbl = m.group("label").strip()
        if lbl in cues:
            cand_name = m.group("name").strip(" .:")
            # Avoid picking prose fragments that are not IUPAC names
            if len(cand_name) >= 12 and ("-" in cand_name or "(" in cand_name):
                cues[lbl]["iupac_names"].append(cand_name)

    # 2. Paragraph- and sentence-level formula + substituent anchoring
    raw_paras = [p.strip() for p in re.split(r"\n{2,}", clean_ctx) if p.strip()]
    section_prefixes = (
        ("Preceding text:", "preceding"),
        ("Following text:", "following"),
        ("Cross-referenced paragraphs:", "cross_ref"),
        ("In-text callouts:", "callout"),
    )
    para_sections: list[str] = []
    cur_section = "unsectioned"
    for p_str in raw_paras:
        para_head_lines = [ln.lstrip() for ln in p_str.splitlines()[:2]]
        for prefix, sec_name in section_prefixes:
            if any(ln.startswith(prefix) for ln in para_head_lines):
                cur_section = sec_name
                break
        para_sections.append(cur_section)
    has_sections = any(sec != "unsectioned" for sec in para_sections)
    last_preceding_idx = max(
        (i for i, sec in enumerate(para_sections) if sec == "preceding"),
        default=-1,
    )
    first_following_idx = next(
        (i for i, sec in enumerate(para_sections) if sec == "following"),
        -1,
    )

    active_heading_labels: list[str] = []
    other_heading_active = False
    for p_idx, p_str in enumerate(raw_paras):
        # Identify which target labels are explicitly mentioned in this paragraph
        matched_labels: list[str] = []
        for lbl in labels:
            if re.search(
                _label_sentence_pattern(lbl),
                p_str,
                re.IGNORECASE if lbl.isdigit() else 0,
            ):
                matched_labels.append(lbl)

        is_heading_line = any(
            ln.lstrip().startswith("#") for ln in p_str.splitlines()
        ) or bool(_IUPAC_HEADING_RE.search(p_str))
        if is_heading_line and matched_labels:
            active_heading_labels = list(matched_labels)
            other_heading_active = False
        elif is_heading_line and any(_has_other_compound_ids(p_str, lbl) for lbl in labels):
            active_heading_labels = []
            other_heading_active = True
        elif not matched_labels and active_heading_labels:
            # Characterization paragraph immediately following an experimental heading
            if _FORMULA_CANDIDATE_RE.search(p_str):
                matched_labels = list(active_heading_labels)
            active_heading_labels = []
            other_heading_active = False
        elif not matched_labels and other_heading_active:
            active_heading_labels = []
            other_heading_active = False
            continue
        else:
            active_heading_labels = []
            other_heading_active = False

        if (
            not matched_labels
            and len(labels) == 1
            and allow_unanchored_fallback
            and not _is_single_letter_label(labels[0])
        ):
            # Single-entity fallback: restrict so arbitrary unrelated paragraphs from
            # adjacent pages or other compounds are not blindly bound to labels[0].
            if has_sections:
                is_adjacent = p_idx in (last_preceding_idx, first_following_idx)
            else:
                is_adjacent = len(raw_paras) <= 2 or p_idx in (0, len(raw_paras) - 1)
            no_other_ids = not _has_other_compound_ids(p_str, labels[0])
            if _FORMULA_CANDIDATE_RE.search(p_str) and no_other_ids and is_adjacent:
                matched_labels = [labels[0]]

        if not matched_labels:
            continue

        # Attach formulas only when uniquely anchored to a single label in that paragraph/sentence
        sentences = re.split(
            r"(?<!\bAnal\.)(?<!\bCalcd\.)(?<!\bcompd\.)(?<!\bCompd\.)(?<!\bFig\.)(?<=[.!?;])\s+",
            p_str,
        )
        for sent in sentences:
            sent_labels = [
                lbl
                for lbl in matched_labels
                if re.search(
                    _label_sentence_pattern(lbl),
                    sent,
                    re.IGNORECASE if lbl.isdigit() else 0,
                )
            ]
            if (
                not sent_labels
                and len(matched_labels) == 1
                and not _is_single_letter_label(matched_labels[0])
                and not _has_other_compound_ids(sent, matched_labels[0])
            ):
                sent_labels = matched_labels

            if len(sent_labels) == 1:
                target_lbl = sent_labels[0]
                for fm in _FORMULA_CANDIDATE_RE.finditer(sent):
                    raw_f = fm.group(1)
                    if _parse_formula_components(raw_f):
                        if raw_f not in cues[target_lbl]["formulas"]:
                            cues[target_lbl]["formulas"].append(raw_f)
                        sent_adducts = _extract_adducts(sent)
                        if not sent_adducts and len(matched_labels) == 1:
                            sent_adducts = _extract_adducts(p_str)
                        for add in sorted(sent_adducts):
                            tag = _ADDUCT_TAG_MAP.get(add, f"[M+{add}]+")
                            if tag not in cues[target_lbl]["adducts"]:
                                cues[target_lbl]["adducts"].append(tag)
                # Explicit substituent phrases like "2-chloro-6-fluorophenyl"
                for sm in _SUBSTITUENT_LOCANT_RE.finditer(sent):
                    sub_txt = sm.group(1).strip()
                    sub_lower = sub_txt.lower()
                    if len(sub_txt) >= 8 and any(
                        tok in sub_lower for tok in ("phenyl", "pyridin", "benzyl", "benzoyl")
                    ):
                        if sub_txt not in cues[target_lbl]["substituents"]:
                            cues[target_lbl]["substituents"].append(sub_txt)

    return cues


def _is_markush_smiles(smiles: str) -> bool:
    return bool(re.search(r"\[\*:\d+\]|\[\d+\*\]", smiles or ""))


def _resolve_chembl_settings(
    validation_config: Any,
    *,
    enable_chembl: bool,
    chembl_severity_threshold: int,
    chembl_exempt_macrocycles: bool,
    chembl_exempt_carbenes: bool,
) -> tuple[bool, int, bool, bool]:
    """Resolve effective ChEMBL flags from MoleculeValidationConfig when supplied."""
    if validation_config is None:
        return (
            enable_chembl,
            chembl_severity_threshold,
            chembl_exempt_macrocycles,
            chembl_exempt_carbenes,
        )
    return (
        bool(getattr(validation_config, "enable_chembl_checks", enable_chembl)),
        int(getattr(validation_config, "chembl_severity_threshold", chembl_severity_threshold)),
        bool(getattr(validation_config, "chembl_exempt_macrocycles", chembl_exempt_macrocycles)),
        bool(getattr(validation_config, "chembl_exempt_carbenes", chembl_exempt_carbenes)),
    )


def reverify_entity_with_finding(
    ent: Any,
    finding: OracleFinding,
    *,
    enable_chembl: bool = True,
    chembl_severity_threshold: int = 5,
    chembl_exempt_macrocycles: bool = False,
    chembl_exempt_carbenes: bool = False,
    allow_coordination_complexes: bool = False,
    validation_config: Any = None,
) -> OracleFinding:
    """Re-verify a single entity against pre-resolved prose expectations in ``finding``.

    Updates ``finding`` and sets ``provenance_status`` / ``oracle_notes`` on ``ent``
    without re-parsing prose context or touching other entities.
    """
    from rdkit import Chem

    (
        eff_enable_chembl,
        eff_sev_threshold,
        eff_exempt_macro,
        eff_exempt_carbene,
    ) = _resolve_chembl_settings(
        validation_config,
        enable_chembl=enable_chembl,
        chembl_severity_threshold=chembl_severity_threshold,
        chembl_exempt_macrocycles=chembl_exempt_macrocycles,
        chembl_exempt_carbenes=chembl_exempt_carbenes,
    )

    smiles = getattr(ent, "smiles", "")
    smiles_valid = getattr(ent, "smiles_valid", True)
    is_markush = _is_markush_smiles(smiles)

    finding.passed = True
    finding.reasons = []
    finding.provenance_status = "unverified_valid"
    finding.predicted_inchi_key = None
    finding.connectivity_conflict = False

    if not smiles_valid or not smiles:
        finding.passed = False
        finding.provenance_status = "mismatch_flagged"
        finding.reasons.append(getattr(ent, "rdkit_error", None) or "Invalid SMILES")
        ent.provenance_status = "mismatch_flagged"
        ent.oracle_notes = "; ".join(finding.reasons)
        return finding

    mol = _parse_oracle_mol(smiles, allow_coordination_complexes=allow_coordination_complexes)
    if mol is None:
        finding.passed = False
        finding.provenance_status = "mismatch_flagged"
        finding.reasons.append(f"RDKit parse failed for {smiles!r}")
        if hasattr(ent, "smiles_valid"):
            ent.smiles_valid = False
        ent.provenance_status = "mismatch_flagged"
        ent.oracle_notes = "; ".join(finding.reasons)
        return finding

    # 1. ChEMBL structure check (skip dummy-atom Markush templates)
    if eff_enable_chembl and not is_markush:
        if (
            eff_sev_threshold == 5
            and not eff_exempt_macro
            and not eff_exempt_carbene
            and not allow_coordination_complexes
        ):
            chembl_issues = check_chembl_structure(mol)
        else:
            try:
                chembl_issues = check_chembl_structure(
                    mol,
                    severity_threshold=eff_sev_threshold,
                    exempt_macrocycles=eff_exempt_macro,
                    exempt_carbenes=eff_exempt_carbene,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
            except TypeError:
                chembl_issues = check_chembl_structure(mol)
        if chembl_issues:
            finding.passed = False
            finding.reasons.append(f"ChEMBL structure issue: {', '.join(chembl_issues)}")

    if is_markush:
        att_violations = validate_markush_attachments(
            smiles, getattr(ent, "attachment_points", None) or []
        )
        if att_violations:
            finding.passed = False
            finding.reasons.extend(att_violations)

        core_violations = _markush_core_violations(
            smiles,
            finding,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if core_violations:
            finding.passed = False
            finding.reasons.extend(core_violations)

        finding.provenance_status = "mismatch_flagged" if not finding.passed else "unverified_valid"
        ent.provenance_status = finding.provenance_status
        ent.oracle_notes = "; ".join(finding.reasons) if finding.reasons else None
        return finding

    pred_formula = ""
    pred_inchikey = ""
    if not is_markush:
        from rdkit.Chem import rdMolDescriptors

        with RDKIT_CAPTURE_LOCK:
            pred_formula = rdMolDescriptors.CalcMolFormula(mol)
            try:
                pred_inchikey = Chem.MolToInchiKey(mol)
            except Exception:
                pred_inchikey = ""
        finding.predicted_inchi_key = pred_inchikey or None

    # 2. Image vs prose-name connectivity conflict (gates the deterministic override)
    if finding.expected_smiles and not is_markush:
        exp_mol = _parse_oracle_mol(
            finding.expected_smiles,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        if exp_mol is not None and not same_connectivity(mol, exp_mol):
            finding.connectivity_conflict = True

    verified_exact = False

    # 3. Formula / HRMS check across all candidate formulas
    candidate_formulas = _finding_expected_formulas(finding)
    if candidate_formulas and not is_markush:
        matched_formula = next(
            (
                exp_f
                for exp_f in candidate_formulas
                if formulas_compatible(
                    pred_formula, exp_f, context=finding.expected_adduct_context
                )
            ),
            None,
        )
        if matched_formula is not None:
            finding.expected_formula = matched_formula
            verified_exact = True
        else:
            finding.passed = False
            expected_desc = " or ".join(candidate_formulas)
            finding.reasons.append(
                f"Formula mismatch: predicted '{pred_formula}' != expected '{expected_desc}'"
            )

    # 4. Full IUPAC -> InChIKey (14/27) check
    if finding.expected_inchi_key and not is_markush and pred_inchikey:
        exp_ik = finding.expected_inchi_key
        if pred_inchikey == exp_ik:
            verified_exact = True
        elif pred_inchikey[:14] == exp_ik[:14]:
            # Connectivity identical; check tautomer-canonical equivalence before flagging
            # stereo/tautomer diff
            verified_exact = True
        else:
            finding.passed = False
            finding.reasons.append(
                f"IUPAC InChIKey mismatch for '{finding.expected_iupac}': "
                f"predicted {pred_inchikey[:14]} != expected {exp_ik[:14]}"
            )
    elif (
        not is_markush
        and finding.expected_smiles
        and finding.connectivity_conflict
        and (not pred_inchikey or not finding.expected_inchi_key)
    ):
        finding.passed = False
        finding.reasons.append(
            f"IUPAC connectivity mismatch for '{finding.expected_iupac or finding.expected_smiles}'"
        )

    # 5. Explicit substituent motif substructure check (e.g. "2-chloro-6-fluorophenyl")
    if not is_markush:
        for sub_name, rad_smi in zip(
            finding.expected_substructure_names,
            finding.expected_substructure_smiles,
            strict=True,
        ):
            with RDKIT_CAPTURE_LOCK:
                rad_mol = Chem.MolFromSmiles(rad_smi)
                if rad_mol is None:
                    continue
                pat = _radical_pattern(rad_mol)
                matched = pat is None or mol.HasSubstructMatch(pat)
            if not matched:
                finding.passed = False
                finding.reasons.append(
                    f"Substituent motif mismatch: prose specifies '{sub_name}', which is absent in "
                    "predicted SMILES"
                )

    if not finding.passed:
        finding.provenance_status = "mismatch_flagged"
    elif verified_exact:
        finding.provenance_status = "verified_exact"
    else:
        finding.provenance_status = "unverified_valid"

    ent.provenance_status = finding.provenance_status
    ent.oracle_notes = "; ".join(finding.reasons) if finding.reasons else None
    return finding


def verify_entities_with_oracle(
    entities: list[Any],
    context: str = "",
    *,
    full_doc_text: str = "",
    enable_chembl: bool = True,
    chembl_severity_threshold: int = 5,
    chembl_exempt_macrocycles: bool = False,
    chembl_exempt_carbenes: bool = False,
    allow_coordination_complexes: bool = False,
    validation_config: Any = None,
) -> list[OracleFinding]:
    """Run deterministic OCSR oracle checks on RDKit-valid entities.

    Checks ChEMBL structure quality, Formula/HRMS consistency, py2opsin IUPAC -> InChIKey (14/27),
    and explicit locant-numbered substituent motifs.
    Sets ``provenance_status`` and ``oracle_notes`` directly on each entity.
    """
    from rdkit import Chem

    (
        eff_enable_chembl,
        eff_sev_threshold,
        eff_exempt_macro,
        eff_exempt_carbene,
    ) = _resolve_chembl_settings(
        validation_config,
        enable_chembl=enable_chembl,
        chembl_severity_threshold=chembl_severity_threshold,
        chembl_exempt_macrocycles=chembl_exempt_macrocycles,
        chembl_exempt_carbenes=chembl_exempt_carbenes,
    )

    findings: list[OracleFinding] = []
    if not entities:
        return findings

    _log_opsin_availability_once()

    entity_meta: list[tuple[Any, str, bool, list[str]]] = []
    all_cue_labels: list[str] = []
    seen_cue_labels: set[str] = set()
    for ent in entities:
        label = getattr(ent, "label", "")
        smiles = getattr(ent, "smiles", "")
        is_markush = _is_markush_smiles(smiles)
        member_labels = expand_label_range(label) if (is_markush and label) else []
        entity_meta.append((ent, label, is_markush, member_labels))
        candidate_labels = ([label] if label else []) + member_labels
        for c_lbl in candidate_labels:
            if c_lbl and c_lbl not in seen_cue_labels:
                seen_cue_labels.add(c_lbl)
                all_cue_labels.append(c_lbl)

    cues_by_label = extract_context_cues_for_labels(context, all_cue_labels)
    if full_doc_text and full_doc_text.strip() and all_cue_labels:
        visual_blocks = [m.group(0) for m in _VISUAL_BLOCK_RE.finditer(full_doc_text)]
        prose_full_doc = _VISUAL_BLOCK_RE.sub(" ", full_doc_text)
        ambiguous_single_labels = {
            lbl
            for lbl in all_cue_labels
            if _is_single_letter_label(lbl)
            and sum(
                1
                for block in visual_blocks
                if _visual_block_mentions_label(block, lbl)
            )
            > 1
        }
        missing_labels = [
            lbl
            for lbl in all_cue_labels
            if lbl not in ambiguous_single_labels
            and not cues_by_label.get(lbl, {}).get("iupac_names")
            and not cues_by_label.get(lbl, {}).get("formulas")
        ]
        if missing_labels and prose_full_doc.strip():
            fallback_cues = extract_context_cues_for_labels(
                prose_full_doc,
                missing_labels,
                allow_unanchored_fallback=False,
            )
            for lbl in missing_labels:
                fb = fallback_cues.get(lbl)
                if not fb:
                    continue
                cur = cues_by_label.setdefault(lbl, {})
                for key in ("iupac_names", "formulas", "adducts", "substituents"):
                    if not cur.get(key) and fb.get(key):
                        cur[key] = list(fb[key])

    # Batch resolve all IUPAC names and radical substituents in one py2opsin call each
    all_iupac: list[str] = []
    all_subs: list[str] = []
    for _ent, label, is_markush, member_labels in entity_meta:
        if is_markush:
            member_hits = 0
            for m_lbl in member_labels:
                m_names = cues_by_label.get(m_lbl, {}).get("iupac_names", [])
                if m_names:
                    member_hits += 1
                    for nm in m_names[:1]:
                        if nm not in all_iupac:
                            all_iupac.append(nm)
                    if member_hits >= _MAX_MARKUSH_MEMBERS:
                        break
        else:
            lbl_cues = cues_by_label.get(label, {})
            for nm in lbl_cues.get("iupac_names", []):
                if nm not in all_iupac:
                    all_iupac.append(nm)
            for sb in lbl_cues.get("substituents", []):
                if sb not in all_subs:
                    all_subs.append(sb)

    iupac_resolved_map = _resolve_iupac_names_with_fallback(all_iupac) if all_iupac else {}
    sub_smiles_map = _resolve_iupac_via_opsin(all_subs, wildcard_radicals=True) if all_subs else {}

    for ent, label, is_markush, member_labels in entity_meta:
        finding = OracleFinding(label=label)
        lbl_cues = cues_by_label.get(label, {})

        # Resolve prose expectations once, so hints survive even when the
        # predicted SMILES cannot be parsed at all.
        if is_markush:
            for m_lbl in member_labels:
                if len(finding.expected_member_smiles) >= _MAX_MARKUSH_MEMBERS:
                    break
                for nm in cues_by_label.get(m_lbl, {}).get("iupac_names", []):
                    pair = iupac_resolved_map.get(nm)
                    if not pair:
                        continue
                    eff_name, cand_smi = pair
                    cand_mol = _parse_oracle_mol(
                    cand_smi,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
                    if cand_mol is None:
                        continue
                    finding.expected_member_iupac.append(eff_name)
                    finding.expected_member_smiles.append(cand_smi)
                    break
        else:
            formulas = list(dict.fromkeys(lbl_cues.get("formulas", [])))
            if formulas:
                finding.expected_formulas = formulas
                finding.expected_formula = formulas[0]
            adducts = lbl_cues.get("adducts", [])
            if adducts:
                finding.expected_adduct_context = " ".join(adducts)

            for nm in lbl_cues.get("iupac_names", []):
                pair = iupac_resolved_map.get(nm)
                if not pair:
                    continue
                eff_name, cand_smi = pair
                cand_mol = _parse_oracle_mol(
                    cand_smi,
                    allow_coordination_complexes=allow_coordination_complexes,
                )
                if cand_mol is None:
                    continue
                with RDKIT_CAPTURE_LOCK:
                    try:
                        cand_ik = Chem.MolToInchiKey(cand_mol)
                    except Exception:
                        cand_ik = ""
                finding.expected_iupac = eff_name
                finding.expected_smiles = cand_smi
                finding.expected_inchi_key = cand_ik or None
                break

            for sub_name in lbl_cues.get("substituents", []):
                rad_smi = sub_smiles_map.get(sub_name)
                if not rad_smi:
                    continue
                with RDKIT_CAPTURE_LOCK:
                    rad_mol = Chem.MolFromSmiles(rad_smi)
                if rad_mol is not None:
                    finding.expected_substructure_smiles.append(rad_smi)
                    finding.expected_substructure_names.append(sub_name)

        reverify_entity_with_finding(
            ent,
            finding,
            enable_chembl=eff_enable_chembl,
            chembl_severity_threshold=eff_sev_threshold,
            chembl_exempt_macrocycles=eff_exempt_macro,
            chembl_exempt_carbenes=eff_exempt_carbene,
            allow_coordination_complexes=allow_coordination_complexes,
        )
        findings.append(finding)

    return findings


def verify_markush_example(
    scaffold_smiles: str,
    substituents: dict[str, str],
    *,
    expected_iupac: Optional[str] = None,
    expected_formula: Optional[str] = None,
) -> tuple[Optional[str], OracleFinding]:
    """Assemble a Markush compound via `assemble_markush_single` and verify with the OCSR oracle."""
    from types import SimpleNamespace

    from ae.core.schema.domain_tools.chemistry import assemble_markush_single

    assembled_smi, err = assemble_markush_single(scaffold_smiles, substituents)
    if assembled_smi is None:
        return None, OracleFinding(
            label="markush",
            provenance_status="mismatch_flagged",
            passed=False,
            reasons=[err or "Markush assembly failed"],
        )

    context_parts: list[str] = []
    if expected_iupac:
        context_parts.append(f"### 1. {expected_iupac} (markush)")
    if expected_formula:
        context_parts.append(f"Compound markush HRMS calcd for {expected_formula}.")
    dummy_ent = SimpleNamespace(
        label="markush",
        smiles=assembled_smi,
        smiles_valid=True,
        rdkit_error=None,
        provenance_status="unverified_valid",
        oracle_notes=None,
    )
    findings = verify_entities_with_oracle([dummy_ent], context="\n\n".join(context_parts))
    return assembled_smi, findings[0]

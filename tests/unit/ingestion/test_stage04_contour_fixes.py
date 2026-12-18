"""Targeted regression tests for Stage 04 contour fixes."""

from __future__ import annotations

import re
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
    MoleculeValidationConfig,
)
from ae.ingestion.parsers.gemini.profile_utils import build_stage_fingerprint
from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
from ae.ingestion.parsers.gemini.stages import ocsr_oracle, rdkit_validation
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
    _label_sentence_pattern,
    _parse_oracle_mol,
    check_chembl_structure,
    check_chembl_structure_detailed,
    extract_context_cues_for_labels,
    verify_entities_with_oracle,
)
from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
    SmilesCorrectionItem,
    SmilesCorrectionResponse,
    VisualRoundTripItem,
    VisualRoundTripResponse,
    validate_and_canonicalize,
    validate_and_correct_entities,
)

_ARTIFACT_MESSAGES = [
    "inchi: accepted unusual valence(s) for Tc",
    "inchi: unknown element(s) Tc",
    "unrecognized bond type: 9",
    "V3000 mol file",
    "molecule has a bond with an illegal type",
    "molecule has a radical that is not found in the known list",
]
_STRUCTURAL_MESSAGES = [
    "crossed bond in ring",
    "stereo mismatch on double bond",
    "overlapping atoms",
]


@pytest.fixture
def fake_chembl_checker(monkeypatch):
    from chembl_structure_pipeline import checker as chembl_checker

    state: dict[str, list[str]] = {"messages": []}

    def _fake_check_molblock(_molblock):
        return [(6, message) for message in state["messages"]]

    monkeypatch.setattr(chembl_checker, "check_molblock", _fake_check_molblock)
    return state


def test_chembl_coordination_filter_suppresses_artifacts_and_keeps_defects(
    fake_chembl_checker,
) -> None:
    state = fake_chembl_checker
    state["messages"] = _ARTIFACT_MESSAGES + _STRUCTURAL_MESSAGES

    # TcO3(TACN)+: metal coordination without explicit dative bonds.
    tco = _parse_oracle_mol("[Tc](=O)(=O)(=O)N1CCNCCNCC1", allow_coordination_complexes=True)
    assert tco is not None
    filtered_tco_off = check_chembl_structure_detailed(tco)
    filtered_tco_on = check_chembl_structure_detailed(
        tco, allow_coordination_complexes=True
    )
    assert len(filtered_tco_off) == len(_ARTIFACT_MESSAGES) + len(_STRUCTURAL_MESSAGES)
    on_messages = [msg for _, msg in filtered_tco_on]
    assert not any("inchi:" in msg.lower() for msg in on_messages)
    # Without a dative bond, bond-type / V3000 suppressions must not apply.
    assert any("unrecognized bond type: 9" in msg.lower() for msg in on_messages)
    for structural in _STRUCTURAL_MESSAGES:
        assert any(structural in msg.lower() for msg in on_messages)

    # Dative-bonded Pt complex: suppress InChI + dative/V3000 artifacts.
    pt = _parse_oracle_mol(
        "[NH3]->[Pt]([NH3])([NH3])([NH3])(Cl)Cl",
        allow_coordination_complexes=True,
    )
    assert pt is not None
    pt_on = [
        msg
        for _, msg in check_chembl_structure_detailed(pt, allow_coordination_complexes=True)
    ]
    for suppressed in (
        "inchi: accepted unusual valence(s)",
        "inchi: unknown element(s)",
        "unrecognized bond type: 9",
        "v3000 mol file",
        "molecule has a bond with an illegal type",
    ):
        assert not any(suppressed in msg.lower() for msg in pt_on)
    for structural in _STRUCTURAL_MESSAGES:
        assert any(structural in msg.lower() for msg in pt_on)

    # P-Re radical: P radical next to metal is a coordination artifact.
    pr_radical = _parse_oracle_mol(
        "[P](=O)(c1ccccc1)(c2ccccc2)->[Re](=O)(=O)(=O)",
        allow_coordination_complexes=True,
    )
    assert pr_radical is not None
    pr_off = check_chembl_structure(pr_radical)
    assert any("radical" in msg.lower() for msg in pr_off)
    pr_on = check_chembl_structure(pr_radical, allow_coordination_complexes=True)
    assert not any("radical" in msg.lower() for msg in pr_on)
    for structural in _STRUCTURAL_MESSAGES:
        assert any(structural in msg.lower() for msg in pr_on)

    # Organic radical disconnected from the metal is a real defect and stays flagged.
    mixed = _parse_oracle_mol("[Tc](=O)(=O)=O.[CH3]", allow_coordination_complexes=True)
    assert mixed is not None
    mixed_on = [
        msg
        for _, msg in check_chembl_structure_detailed(mixed, allow_coordination_complexes=True)
    ]
    assert any("radical" in msg.lower() for msg in mixed_on)

    # Organic molecules must not get coordination suppression at all.
    ethanol = _parse_oracle_mol("CCO")
    assert ethanol is not None
    ethanol_on = [
        msg
        for _, msg in check_chembl_structure_detailed(ethanol, allow_coordination_complexes=True)
    ]
    assert len(ethanol_on) == len(_ARTIFACT_MESSAGES) + len(_STRUCTURAL_MESSAGES)


def test_rdkit_chembl_wrappers_forward_allow_coordination(monkeypatch) -> None:
    detailed_calls: list[dict] = []
    simple_calls: list[dict] = []

    def _fake_detailed(_mol, **kwargs):
        detailed_calls.append(kwargs)
        return []

    def _fake_simple(_mol, **kwargs):
        simple_calls.append(kwargs)
        return []

    monkeypatch.setattr(rdkit_validation, "check_chembl_structure_detailed", _fake_detailed)
    monkeypatch.setattr(rdkit_validation, "check_chembl_structure", _fake_simple)

    mol = _parse_oracle_mol("[Tc](=O)(=O)=O", allow_coordination_complexes=True)
    assert mol is not None
    assert (
        rdkit_validation._call_chembl_detailed(
            mol,
            severity_threshold=5,
            exempt_macrocycles=False,
            exempt_carbenes=False,
            allow_coordination_complexes=True,
        )
        == []
    )
    assert detailed_calls[-1].get("allow_coordination_complexes") is True
    assert (
        rdkit_validation._call_chembl_simple(
            mol,
            severity_threshold=5,
            exempt_macrocycles=False,
            exempt_carbenes=False,
            allow_coordination_complexes=True,
        )
        == []
    )
    assert simple_calls[-1].get("allow_coordination_complexes") is True


def test_candidate_regression_gate_forwards_allow_coordination(monkeypatch) -> None:
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    new_smiles = "[Tc](=O)(=O)(=O)N1CCNCCN1"
    _, old_can, _ = validate_and_canonicalize(old_smiles, allow_coordination_complexes=True)
    _, new_can, _ = validate_and_canonicalize(new_smiles, allow_coordination_complexes=True)
    assert old_can != new_can

    calls: list[dict] = []

    def _fake_detailed(mol, **kwargs):
        calls.append(kwargs)
        from rdkit import Chem

        if Chem.MolToSmiles(mol) == old_can:
            return [(6, "inchi: accepted unusual valence(s)")]
        return []

    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure_detailed", _fake_detailed)
    monkeypatch.setattr(rdkit_validation, "check_chembl_structure_detailed", _fake_detailed)

    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles=new_smiles)]
    )
    cfg = IngestionConfig(
        gemini=GeminiParserConfig(
            defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"),
            molecules=MoleculeValidationConfig(
                validate_rdkit=True,
                enable_ocsr_oracle=True,
                max_retries=1,
                enable_chembl_checks=True,
            ),
        )
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=old_smiles)],
        crop_paths=[],
        client=client,
        config=cfg,
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    assert updated[0].smiles == new_can
    assert updated[0].provenance_status == "unverified_valid"
    assert any(call.get("allow_coordination_complexes") is True for call in calls)


def test_vicor_forwards_allow_coordination(monkeypatch, tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "scheme.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    calls: list[dict] = []

    def _fake_chembl(_mol, **kwargs):
        calls.append(kwargs)
        return []

    monkeypatch.setattr(rdkit_validation, "_call_chembl_detailed", _fake_chembl)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Chain is one carbon shorter",
                corrected_smiles="CCCCCC(=O)O",
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles="CCCCCCC(=O)O", smiles_valid=True)
    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="all_unverified",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=True,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
    )
    assert calls
    assert all(call.get("allow_coordination_complexes") is True for call in calls)


def _run_vicor_check(
    ent: ChemicalEntity,
    crop,
    client: MagicMock,
    replacements: dict[str, str],
    *,
    enable_chembl: bool,
    allow_coordination_complexes: bool,
) -> None:
    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        replacements,
        mode="all_unverified",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=enable_chembl,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=allow_coordination_complexes,
    )


def test_vicor_rejects_candidate_that_drops_metal_atom(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    organic_candidate = "CCN1CCN(CCCN2C3CCC2C(C(=O)OC)C(c2ccc(Cl)cc2)C3)CC1"
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Chelate ring removed and metal dropped",
                corrected_smiles=organic_candidate,
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert ent.smiles == old_smiles
    assert replacements == {}
    assert ent.provenance_status == "mismatch_flagged"
    notes = ent.oracle_notes or ""
    assert "visual_roundtrip_rejected_metal_loss" in notes
    assert organic_candidate in notes


def test_vicor_accepts_metal_preserving_correction(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    corrected_smiles = "[Tc](=O)(=O)(=O)N1CCNCCN1"
    _, expected_can, _ = validate_and_canonicalize(
        corrected_smiles, allow_coordination_complexes=True
    )
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Macrocycle ring size corrected",
                corrected_smiles=corrected_smiles,
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert ent.smiles == expected_can
    assert replacements == {old_smiles: expected_can}
    assert ent.provenance_status == "unverified_valid"
    notes = ent.oracle_notes or ""
    assert "visual_roundtrip_corrected" in notes
    assert "visual_roundtrip_rejected_metal_loss" not in notes


def test_vicor_without_coordination_flag_accepts_organic_correction(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "organic.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "CCCCCCC(=O)O"
    corrected_smiles = "CCCCCC(=O)O"
    _, expected_can, _ = validate_and_canonicalize(corrected_smiles)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Chain is one carbon shorter",
                corrected_smiles=corrected_smiles,
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=False,
    )

    assert ent.smiles == expected_can
    assert replacements == {old_smiles: expected_can}
    assert ent.provenance_status == "unverified_valid"
    assert "visual_roundtrip_rejected_metal_loss" not in (ent.oracle_notes or "")


def test_single_letter_label_requires_explicit_anchors() -> None:
    pattern = _label_sentence_pattern("A")
    assert not re.search(pattern, "A solution of the residue gave the product.")
    assert not re.search(pattern, "Compound AB was isolated.")
    for anchored in (
        "Compound A gave the product",
        "compd. A was isolated",
        "Complex A absorbed light",
        "Ligand A coordinates",
        "Panel A shows data",
        "Isomer A was formed",
        "Derivative A showed activity",
        "Adduct A was detected",
        "(A) gave the product",
        "**A** showed activity",
        "Figure 6A shows substituent effects",
        "Figure 6 A shows substituent effects",
        "Scheme 2-A was followed",
        "Table 2 A lists values",
        "A = 4-fluorophenyl",
        "; A — 4-chlorophenyl",
        "\nA: 4-bromophenyl",
        "- **A** = 4-fluorophenyl",
        "| A | 5 |",
    ):
        assert re.search(pattern, anchored), anchored

    for anchored in (
        "Compound A",
        "**A** =",
        "(A)",
        "Figure 6A:",
        "A =",
    ):
        ctx = f"{anchored} HRMS calcd for C10H12N2O."
        cues = extract_context_cues_for_labels(ctx, ["A"])
        assert cues["A"]["formulas"] == ["C10H12N2O"], anchored

    cues_article = extract_context_cues_for_labels(
        "A solution of the residue gave HRMS calcd for C10H12N2O.",
        ["A"],
    )
    assert cues_article["A"]["formulas"] == []


def test_single_letter_panels_do_not_cross_leak_substituents() -> None:
    ctx = (
        "Figure 6. Substituent variation across panels. "
        "**A** = 4-fluorophenyl; **B** = 4-chlorophenyl; **C** = 4-bromophenyl.\n\n"
        "Figure 9. Additional analogs.\n"
        "- **A** = 2-chloro-6-fluorophenyl\n"
        "- **E** = 3,4-dichlorophenyl\n"
    )
    cues = extract_context_cues_for_labels(ctx, ["A", "B", "C", "E"])
    assert cues["B"]["substituents"] == ["4-chlorophenyl"]
    assert cues["C"]["substituents"] == ["4-bromophenyl"]
    assert cues["E"]["substituents"] == ["3,4-dichlorophenyl"]
    assert "4-chlorophenyl" not in cues["A"]["substituents"]
    assert "4-bromophenyl" not in cues["A"]["substituents"]
    assert "3,4-dichlorophenyl" not in cues["A"]["substituents"]


def test_full_doc_fallback_strips_visual_blocks_and_blocks_ambiguous_single_letters() -> None:
    ent_5a = ChemicalEntity(label="5a", smiles="CCO", smiles_valid=True)
    full_doc_5a = (
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Compound 5a: HRMS calcd for C10H14N2O.\n"
        "</visual>\n\n"
        "Compound 5a: HRMS calcd for C12H16N2O.\n"
    )
    findings_5a = verify_entities_with_oracle(
        [ent_5a],
        context="Scheme 1 shows synthesized compounds 5a-5d.",
        full_doc_text=full_doc_5a,
        enable_chembl=False,
    )
    assert findings_5a[0].expected_formula == "C12H16N2O"

    # 5a fallback is preserved even when 5a appears in multiple visual blocks.
    full_doc_5a_multi = (
        '<visual id="Scheme_1" type="molecular_structure">\n'
        "Compound 5a: HRMS calcd for C10H14N2O.\n"
        "</visual>\n\n"
        '<visual id="Scheme_2" type="molecular_structure">\n'
        "Compound 5a: HRMS calcd for C11H15N2O.\n"
        "</visual>\n\n"
        "Compound 5a: HRMS calcd for C12H16N2O.\n"
    )
    findings_5a_multi = verify_entities_with_oracle(
        [ChemicalEntity(label="5a", smiles="CCO", smiles_valid=True)],
        context="Scheme 1 shows synthesized compounds 5a-5d.",
        full_doc_text=full_doc_5a_multi,
        enable_chembl=False,
    )
    assert findings_5a_multi[0].expected_formula == "C12H16N2O"

    # Ambiguous single-letter label across multiple visual blocks: no full-doc fallback.
    full_doc_a = (
        '<visual id="Fig_6" type="molecular_structure">\n'
        "Figure 6A = C10H12N2O\n"
        "</visual>\n\n"
        '<visual id="Fig_9" type="molecular_structure">\n'
        "Figure 9A = C20H22N2O\n"
        "</visual>\n\n"
        "Compound A: HRMS calcd for C30H32N2O.\n"
    )
    findings_a = verify_entities_with_oracle(
        [ChemicalEntity(label="A", smiles="CCO", smiles_valid=True)],
        context="No compound mention in prose.",
        full_doc_text=full_doc_a,
        enable_chembl=False,
    )
    assert findings_a[0].expected_formula is None


def test_parse_visuals_fingerprint_includes_oracle_logic_version() -> None:
    cfg = IngestionConfig()
    fp = build_stage_fingerprint("parse_visuals", cfg)
    assert fp["oracle_logic_version"] == 2
    without_version = {k: v for k, v in fp.items() if k != "oracle_logic_version"}
    assert fp != without_version
    assert "oracle_logic_version" not in build_stage_fingerprint("parse_text", cfg)


def test_roundtrip_risky_includes_compact_coordination_complexes() -> None:
    complex_smiles = "CCOC(=O)C1[N]([Tc]=[O])CCN1C(C(=O)OCC)C(C)(C)S"
    assert (
        rdkit_validation._is_roundtrip_risky_molecule(
            complex_smiles, allow_coordination_complexes=True
        )
        is True
    )
    assert (
        rdkit_validation._is_roundtrip_risky_molecule(
            complex_smiles, allow_coordination_complexes=False
        )
        is False
    )
    # Simple inorganic oxo anion with no organic ligand is not worth a VLM call.
    assert (
        rdkit_validation._is_roundtrip_risky_molecule(
            "[O]=[Tc](=[O])(=[O])[O-]", allow_coordination_complexes=True
        )
        is False
    )
    # Alkali salt counterions are excluded and the molecule is too small anyway.
    assert (
        rdkit_validation._is_roundtrip_risky_molecule(
            "CC(=O)O[Na]", allow_coordination_complexes=True
        )
        is False
    )


def test_vicor_targeted_repair_recovers_missing_corrected_smiles(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    repaired_smiles = "[Tc](=O)(=O)(=O)N1CCNCCN1"
    _, expected_can, _ = validate_and_canonicalize(
        repaired_smiles, allow_coordination_complexes=True
    )
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring has the wrong size",
                    corrected_smiles=None,
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring has the wrong size",
                    corrected_smiles=repaired_smiles,
                )
            ]
        ),
    ]
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 2
    assert ent.smiles == expected_can
    assert replacements == {old_smiles: expected_can}
    assert ent.provenance_status == "unverified_valid"
    notes = ent.oracle_notes or ""
    assert "visual_roundtrip_mismatch" in notes
    assert "visual_roundtrip_repaired" in notes
    repair_prompt = client.generate_structured.call_args_list[1][0][0][-1]
    assert "hypothesis" in repair_prompt.lower()
    assert "Chelate ring has the wrong size" in repair_prompt


def test_vicor_targeted_repair_rejects_metal_loss(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    organic_candidate = "CCN1CCN(CCCN2C3CCC2C(C(=O)OC)C(c2ccc(Cl)cc2)C3)CC1"
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring removed",
                    corrected_smiles=None,
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring removed",
                    corrected_smiles=organic_candidate,
                )
            ]
        ),
    ]
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 2
    assert ent.smiles == old_smiles
    assert replacements == {}
    assert ent.provenance_status == "mismatch_flagged"
    notes = ent.oracle_notes or ""
    assert "visual_roundtrip_mismatch" in notes
    assert "visual_roundtrip_repaired" not in notes


def test_vicor_targeted_repair_rejects_chembl_regression(tmp_path, monkeypatch) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    repaired_smiles = "[Tc](=O)(=O)(=O)N1CCNCCN1"
    _, old_can, _ = validate_and_canonicalize(
        old_smiles, allow_coordination_complexes=True
    )
    _, new_can, _ = validate_and_canonicalize(
        repaired_smiles, allow_coordination_complexes=True
    )

    def _fake_detailed(mol, **_kwargs):
        from rdkit import Chem

        if Chem.MolToSmiles(mol) == old_can:
            return []
        if Chem.MolToSmiles(mol) == new_can:
            return [(6, "new structural issue")]
        return []

    monkeypatch.setattr(rdkit_validation, "_call_chembl_detailed", _fake_detailed)
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring has the wrong size",
                    corrected_smiles="",
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring has the wrong size",
                    corrected_smiles=repaired_smiles,
                )
            ]
        ),
    ]
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=True,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 2
    assert ent.smiles == old_smiles
    assert replacements == {}
    assert ent.provenance_status == "mismatch_flagged"
    assert "visual_roundtrip_repaired" not in (ent.oracle_notes or "")


@pytest.mark.parametrize(
    "response",
    [
        VisualRoundTripResponse(
            items=[VisualRoundTripItem(label="1", matches_drawing=True)]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Chelate ring has the wrong size",
                    corrected_smiles="[Tc](=O)(=O)(=O)N1CCNCCN1",
                )
            ]
        ),
    ],
)
def test_vicor_no_targeted_repair_when_primary_response_usable(tmp_path, response) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    client = MagicMock()
    client.generate_structured.return_value = response
    ent = ChemicalEntity(
        label="1", smiles="[Tc](=O)(=O)(=O)N1CCNCCNCC1", smiles_valid=True
    )
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 1


def test_vicor_no_targeted_repair_after_gate_rejection(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    organic_candidate = "CCN1CCN(CCCN2C3CCC2C(C(=O)OC)C(c2ccc(Cl)cc2)C3)CC1"
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Chelate ring removed",
                corrected_smiles=organic_candidate,
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 1
    assert ent.smiles == old_smiles
    assert ent.provenance_status == "mismatch_flagged"
    assert "visual_roundtrip_rejected_metal_loss" in (ent.oracle_notes or "")


def test_vicor_repair_syntax_microretry_recovers_invalid_coordination_candidate(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    invalid_check = "[Tc](=O)(=O)(=O)N1CCNCCN"
    invalid_repair = "[Tc](=O)(=O)(=O)N1CCNCCNCC"
    repaired = "[Tc](=O)(=O)(=O)N1CCNCCN1"
    _, expected_can, _ = validate_and_canonicalize(
        repaired, allow_coordination_complexes=True
    )
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Macrocycle is open",
                    corrected_smiles=invalid_check,
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Macrocycle is open",
                    corrected_smiles=invalid_repair,
                )
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[SmilesCorrectionItem(label="1", corrected_smiles=repaired)]
        ),
    ]
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 3
    assert ent.smiles == expected_can
    assert replacements == {old_smiles: expected_can}
    assert "visual_roundtrip_repaired" in (ent.oracle_notes or "")
    micro_prompt = client.generate_structured.call_args_list[2][0][0][-1]
    assert invalid_repair in micro_prompt
    assert "unclosed ring" in micro_prompt.lower()


def test_vicor_repair_syntax_microretry_failure_preserves_original_note(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    invalid_check = "[Tc](=O)(=O)(=O)N1CCNCCN"
    invalid_repair = "[Tc](=O)(=O)(=O)N1CCNCCNCC"
    invalid_micro = "C1CC"
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Macrocycle is open",
                    corrected_smiles=invalid_check,
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="1",
                    matches_drawing=False,
                    discrepancy="Macrocycle is open",
                    corrected_smiles=invalid_repair,
                )
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[SmilesCorrectionItem(label="1", corrected_smiles=invalid_micro)]
        ),
    ]
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 3
    assert ent.smiles == old_smiles
    assert replacements == {}
    assert ent.provenance_status == "mismatch_flagged"
    notes = ent.oracle_notes or ""
    assert notes.count("visual_roundtrip_rejected_invalid") == 1
    assert invalid_check in notes
    assert invalid_micro not in notes
    assert "visual_roundtrip_repaired" not in notes


def test_vicor_accepts_valid_pertechnetate_candidate_without_demetallation_gate(
    tmp_path,
) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    candidate = "[O]=[Tc](=[O])(=[O])[O-]"
    _, expected_can, _ = validate_and_canonicalize(
        candidate, allow_coordination_complexes=True
    )
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="Pertechnetate is the correct species",
                corrected_smiles=candidate,
            )
        ]
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles, smiles_valid=True)
    replacements: dict[str, str] = {}

    _run_vicor_check(
        ent,
        crop,
        client,
        replacements,
        enable_chembl=False,
        allow_coordination_complexes=True,
    )

    assert client.generate_structured.call_count == 1
    assert ent.smiles == expected_can
    assert replacements == {old_smiles: expected_can}
    assert "visual_roundtrip_rejected_demetallate" not in (ent.oracle_notes or "")
    assert "visual_roundtrip_repaired" not in (ent.oracle_notes or "")

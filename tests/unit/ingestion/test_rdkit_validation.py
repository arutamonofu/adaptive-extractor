"""Tests for RDKit SMILES validation and self-correction loop in Gemini Ingestion v2."""

from __future__ import annotations

import concurrent.futures
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ae.core.config.optimization_settings import (
    GeminiDefaultsConfig,
    GeminiParserConfig,
    IngestionConfig,
    IngestionStagesConfig,
    MoleculeExtractStageConfig,
    ParseVisualsStagesConfig,
    StageModelConfig,
)
from ae.core.schema.config import resolve_visual_domain_profile
from ae.ingestion.parsers.gemini.schemas import ChemicalEntity, PipelineSummary
from ae.ingestion.parsers.gemini.stages import ocsr_oracle, rdkit_validation
from ae.ingestion.parsers.gemini.stages.ocsr_oracle import (
    OracleFinding,
    same_connectivity,
    substructure_violations,
    verify_entities_with_oracle,
)
from ae.ingestion.parsers.gemini.stages.rdkit_validation import (
    SmilesCorrectionItem,
    SmilesCorrectionResponse,
    VisualRoundTripItem,
    VisualRoundTripResponse,
    _compose_rdkit_correction_prompt,
    _read_rdkit_correction_prompt,
    validate_and_canonicalize,
    validate_and_correct_entities,
)

RJC_CTX = (
    "Compound 15, which had an oxadiazole nucleus with a p-chlorophenyl group at C3, "
    "and a 2-chloro-6-fluorophenyl at C2 of the benzimidazole ring, with MIC 3.125 ug/mL."
)
BAD_15 = "Cn1c(-c2cc(Cl)ccc2F)nc2cc(-c3nc(-c4ccc(Cl)cc4)no3)ccc21"
GOOD_15 = "Cn1c(-c2c(F)cccc2Cl)nc2cc(-c3nc(-c4ccc(Cl)cc4)no3)ccc21"
PARA_15 = "Cn1c(-c2ccc(Cl)cc2F)nc2cc(-c3nc(-c4ccc(Cl)cc4)no3)ccc21"

NAME_37 = (
    "(2-(3-(4-fluorophenyl)-1-phenyl-1H-pyrazol-4-yl)-1H-benzo[d]imidazole-1-yl)"
    "(pyridin-4-yl)methanone"
)
SMI_37 = "O=C(c1ccncc1)n1c(-c2cn(-c3ccccc3)nc2-c2ccc(F)cc2)nc2ccccc21"
CTX_37 = (
    f"### 4.5.25. {NAME_37} (37)\n\n"
    "White powder, yield 76%. ESI-MS: 460.50 (C28H18FN5O, [M+H]+)."
)
BAD_37 = "O=C(c1cccnc1)n1c(-c2cn(-c3ccccc3)nc2-c2ccc(F)cc2)nc2ccccc21"


def _default_config() -> IngestionConfig:
    return IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )


@pytest.fixture
def primed_opsin(monkeypatch):
    """Deterministic py2opsin results without java; mirrors real output shapes."""
    cache = {
        ("2-chloro-6-fluorophenyl", True): "*c1c(F)cccc1Cl",
        ("4-fluorophenyl", True): "*c1ccc(F)cc1",
        ("pyridin-4-yl", True): "*c1ccncc1",
        ("p-chlorophenyl", True): "*c1ccc(Cl)cc1",
        (NAME_37, False): SMI_37,
    }
    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", cache)
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: "/fake/java")
    return cache


@pytest.fixture
def no_opsin(monkeypatch):
    monkeypatch.setattr(ocsr_oracle, "_OPSIN_CACHE", {})
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _x: None)


def test_validate_smiles_valid():
    valid, canonical, err = validate_and_canonicalize("CCO")
    assert valid is True
    assert canonical == "CCO"
    assert err is None

    # Check non-canonical representation gets canonicalized
    valid, canonical, err = validate_and_canonicalize("OCC")
    assert valid is True
    assert canonical == "CCO"
    assert err is None


def test_validate_smiles_invalid():
    valid, canonical, err = validate_and_canonicalize("NOT_A_SMILES")
    assert valid is False
    assert err is not None


def test_validate_smiles_dummy_atoms_markush():
    # Support for RDKit dummy atoms with atom map numbers for unexpanded Markush scaffolds
    valid, canonical, err = validate_and_canonicalize("c1ccc([*:1])cc1")
    assert valid is True
    assert canonical == "c1ccc([*:1])cc1"
    assert err is None


def test_extract_molecules_rdkit_self_correction():
    config = IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )
    client = MagicMock()

    # Self-correction mock provides valid SMILES
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(label="1", corrected_smiles="CCO"),
        ],
    )

    entities = [
        ChemicalEntity(
            label="1",
            name="Berberrubine",
            smiles="INVALID_SMILES_123",
            role="starting_material",
        ),
        ChemicalEntity(
            label="2",
            name="AceticAcid",
            smiles="CC(=O)O",
            role="intermediate",
        ),
    ]

    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=config,
    )

    ent1 = next(e for e in updated if e.label == "1")
    assert ent1.smiles == "CCO"
    assert ent1.smiles_valid is True
    assert ent1.rdkit_error is None
    assert "INVALID_SMILES_123" in replacements
    assert client.generate_structured.call_count == 1


def test_extract_molecules_rdkit_correction_exhausted():
    config = IngestionConfig(
        gemini=GeminiParserConfig(defaults=GeminiDefaultsConfig(model="gemini-3.8-flash"))
    )
    client = MagicMock()

    # Correction keeps returning invalid SMILES
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(label="X", corrected_smiles="STILL_INVALID"),
        ],
    )

    entities = [
        ChemicalEntity(
            label="X",
            smiles="BAD_SMILES_00",
            role="target_product",
        ),
    ]

    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=config,
    )

    ent = updated[0]
    # Retries exhausted: entity kept, marked invalid
    assert ent.smiles_valid is False
    assert ent.rdkit_error is not None
    # Called MoleculeValidationConfig.max_retries times (default 1)
    assert client.generate_structured.call_count == 1


def test_oracle_finding_carries_structured_expectations(primed_opsin):
    ent = ChemicalEntity(label="37", smiles=BAD_37, role="target_product")
    findings = verify_entities_with_oracle([ent], context=CTX_37)
    f = findings[0]
    assert f.provenance_status == "mismatch_flagged"
    assert f.expected_smiles == SMI_37
    assert f.expected_iupac == NAME_37
    assert f.connectivity_conflict is True
    assert f.expected_inchi_key is not None

    bad_ent = ChemicalEntity(label="15", smiles="NOT_A_SMILES", smiles_valid=False)
    f_bad = verify_entities_with_oracle([bad_ent], context=RJC_CTX)[0]
    assert f_bad.provenance_status == "mismatch_flagged"
    assert f_bad.expected_substructure_smiles == ["*c1ccc(Cl)cc1", "*c1c(F)cccc1Cl"]
    assert f_bad.expected_substructure_names == ["p-chlorophenyl", "2-chloro-6-fluorophenyl"]


def test_same_connectivity_tautomer_and_isomer():
    from rdkit import Chem

    a = Chem.MolFromSmiles("C[C@H](O)c1ccccc1")
    b = Chem.MolFromSmiles("CC(O)c1ccccc1")
    assert same_connectivity(a, b) is True

    x = Chem.MolFromSmiles("O=C(c1cccnc1)c1ccccc1")
    y = Chem.MolFromSmiles("O=C(c1ccncc1)c1ccccc1")
    assert same_connectivity(x, y) is False


def test_substructure_violations_empty_and_markush():
    from rdkit import Chem

    plain = OracleFinding(label="1")
    assert substructure_violations(Chem.MolFromSmiles("CCO"), plain) == []

    f = OracleFinding(label="1", expected_substructure_names=["aryl"],
                      expected_substructure_smiles=["*c1ccccc1"])
    assert substructure_violations(Chem.MolFromSmiles("[*:1]c1ccc(Cl)cc1"), f) == []


def test_correction_prompt_injects_hints_and_gate_rejects_wrong_isomer(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=PARA_15)],
    )
    entities = [
        ChemicalEntity(label="15", smiles=BAD_15),
        ChemicalEntity(label="2", smiles="CC(=O)O"),
    ]
    updated, replacements = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=client, config=_default_config(),
        max_attempts=1, context=RJC_CTX,
    )

    prompt = client.generate_structured.call_args[0][0][-1]
    assert "Prose-derived constraints" in prompt
    assert "*c1c(F)cccc1Cl" in prompt
    assert "Label '2'" not in prompt

    ent15 = updated[0]
    _, canon_bad, _ = validate_and_canonicalize(BAD_15)
    assert ent15.smiles == canon_bad
    assert ent15.provenance_status == "mismatch_flagged"
    assert "rejected" in (ent15.oracle_notes or "")
    _, canon_para, _ = validate_and_canonicalize(PARA_15)
    assert canon_para not in replacements.values()


def test_gate_accepts_correct_isomer(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=GOOD_15)],
    )
    entities = [ChemicalEntity(label="15", smiles=BAD_15)]
    updated, replacements = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=client, config=_default_config(),
        max_attempts=1, context=RJC_CTX,
    )
    ent15 = updated[0]
    _, canon_good, _ = validate_and_canonicalize(GOOD_15)
    assert ent15.smiles == canon_good
    assert ent15.provenance_status == "unverified_valid"
    assert "rejected" not in (ent15.oracle_notes or "")
    assert canon_good in replacements.values()


def test_prose_override_when_corrections_exhausted(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="37", corrected_smiles="CCO")],
    )
    entities = [ChemicalEntity(label="37", smiles=BAD_37)]
    updated, _ = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=client, config=_default_config(),
        max_attempts=1, context=CTX_37,
    )
    ent37 = updated[0]
    _, canon_37, _ = validate_and_canonicalize(SMI_37)
    assert ent37.smiles == canon_37
    assert ent37.provenance_status == "verified_exact"
    assert "overridden from prose IUPAC heading" in (ent37.oracle_notes or "")

    # Deterministic override works without any model call
    entities2 = [ChemicalEntity(label="37", smiles=BAD_37)]
    updated2, _ = validate_and_correct_entities(
        entities=entities2, crop_paths=[], client=None, config=_default_config(),
        max_attempts=0, context=CTX_37,
    )
    assert updated2[0].smiles == canon_37


def test_override_blocked_when_formula_disagrees_with_name(primed_opsin):
    ctx = (
        f"### 4.5.25. {NAME_37} (37)\n\n"
        "Compound 37 HRMS calcd for C20H20FN5O."
    )
    entities = [ChemicalEntity(label="37", smiles=BAD_37)]
    updated, _ = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=None, config=_default_config(),
        max_attempts=0, context=ctx,
    )
    ent37 = updated[0]
    _, canon_bad, _ = validate_and_canonicalize(BAD_37)
    assert ent37.smiles == canon_bad
    assert ent37.provenance_status == "mismatch_flagged"


def test_opsin_absent_parity(no_opsin):
    client = MagicMock()
    entities = [ChemicalEntity(label="15", smiles=BAD_15)]
    updated, _ = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=client, config=_default_config(),
        max_attempts=1, context=RJC_CTX,
    )
    assert updated[0].provenance_status == "unverified_valid"
    assert client.generate_structured.call_count == 0

    client2 = MagicMock()
    entities2 = [ChemicalEntity(label="37", smiles=BAD_37)]
    updated2, _ = validate_and_correct_entities(
        entities=entities2, crop_paths=[], client=client2, config=_default_config(),
        max_attempts=1, context=CTX_37,
    )
    # Without OPSIN, isomer is not flagged; matching ESI-MS formula in CTX_37 still verifies
    # formula-level
    assert updated2[0].provenance_status == "verified_exact"
    assert client2.generate_structured.call_count == 0


def test_markush_untouched(primed_opsin):
    from ae.ingestion.parsers.gemini.schemas import AttachmentPoint

    client = MagicMock()
    mk = "[*:1]c1ccc(C2=NC(=N2)C)cc1"
    entities = [
        ChemicalEntity(
            label="m",
            smiles=mk,
            attachment_points=[AttachmentPoint(placeholder="[*:1]", variable="R1")],
        )
    ]
    updated, _ = validate_and_correct_entities(
        entities=entities, crop_paths=[], client=client, config=_default_config(),
        max_attempts=1, context=RJC_CTX,
    )
    assert updated[0].smiles == validate_and_canonicalize(mk)[1]
    assert updated[0].provenance_status == "unverified_valid"
    assert client.generate_structured.call_count == 0


def test_invalid_smiles_accepts_rdkit_valid_candidate_despite_substructure_violations(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=PARA_15)],
    )
    entities = [ChemicalEntity(label="15", smiles="BROKEN(((")]
    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context=RJC_CTX,
    )
    ent15 = updated[0]
    _, canon_para, _ = validate_and_canonicalize(PARA_15)
    assert ent15.smiles_valid is True
    assert ent15.smiles == canon_para
    assert ent15.rdkit_error is None
    assert ent15.provenance_status == "mismatch_flagged"
    assert "accepted RDKit-valid candidate" in (ent15.oracle_notes or "")
    assert replacements["BROKEN((("] == canon_para


def test_noop_candidate_continues_before_substructure_violations(primed_opsin, monkeypatch):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=BAD_15)],
    )
    viol_calls = {"count": 0}

    def _spy_violations(*args, **kwargs):
        viol_calls["count"] += 1
        return []

    monkeypatch.setattr(rdkit_validation, "_candidate_violations", _spy_violations)
    entities = [ChemicalEntity(label="15", smiles=BAD_15)]
    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=2,
        context=RJC_CTX,
    )
    assert viol_calls["count"] == 0
    assert client.generate_structured.call_count == 1
    assert "rejected" not in (updated[0].oracle_notes or "")
    assert replacements == {}


def test_corr_map_normalizes_label_whitespace_and_case():
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="  15A ", corrected_smiles="CCO")],
    )
    entities = [ChemicalEntity(label="15a", smiles="INVALID_@@@")]
    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
    )
    assert updated[0].smiles == "CCO"
    assert updated[0].smiles_valid is True
    assert replacements["INVALID_@@@"] == "CCO"


@pytest.mark.parametrize("level", ["minimal", "low", "medium", "high"])
def test_thinking_level_configured_value_respected(level: str, no_opsin):
    cfg = IngestionConfig(
        stages=IngestionStagesConfig(
            parse_visuals=ParseVisualsStagesConfig(
                molecule=MoleculeExtractStageConfig(
                    model=StageModelConfig(thinking_level=level),
                )
            )
        )
    )
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
    )
    validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles="BAD(((")],
        crop_paths=[],
        client=client,
        config=cfg,
        max_attempts=1,
        context="Compound 1 HRMS calcd for C2H6O.",
    )
    assert client.generate_structured.call_args.kwargs["thinking_level"] == level


def test_pure_syntax_error_without_prose_flags_uses_low_thinking_level(no_opsin):
    for level in ("medium", "high"):
        cfg = IngestionConfig(
            stages=IngestionStagesConfig(
                parse_visuals=ParseVisualsStagesConfig(
                    molecule=MoleculeExtractStageConfig(
                        model=StageModelConfig(thinking_level=level),
                    )
                )
            )
        )
        client = MagicMock()
        client.generate_structured.return_value = SmilesCorrectionResponse(
            corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
        )
        validate_and_correct_entities(
            entities=[ChemicalEntity(label="1", smiles="BAD(((")],
            crop_paths=[],
            client=client,
            config=cfg,
            max_attempts=1,
            context="",
        )
        assert client.generate_structured.call_args.kwargs["thinking_level"] == "low"

    # minimal stays minimal
    cfg_min = IngestionConfig(
        stages=IngestionStagesConfig(
            parse_visuals=ParseVisualsStagesConfig(
                molecule=MoleculeExtractStageConfig(
                    model=StageModelConfig(thinking_level="minimal"),
                )
            )
        )
    )
    client_min = MagicMock()
    client_min.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
    )
    validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles="BAD(((")],
        crop_paths=[],
        client=client_min,
        config=cfg_min,
        max_attempts=1,
    )
    assert client_min.generate_structured.call_args.kwargs["thinking_level"] == "minimal"


def test_deterministic_override_checks_expected_substructures(primed_opsin):
    # Heading resolves to SMI_37, but prose also asserts a 2-chloro-6-fluorophenyl group
    # absent from SMI_37 -> override must be blocked.
    ctx = (
        f"### 4.5.25. {NAME_37} (37)\n\n"
        "Compound 37 also has a 2-chloro-6-fluorophenyl substituent."
    )
    ent = ChemicalEntity(label="37", smiles=BAD_37)
    _, canon_bad, _ = validate_and_canonicalize(BAD_37)
    updated, _ = validate_and_correct_entities(
        entities=[ent],
        crop_paths=[],
        client=None,
        config=_default_config(),
        max_attempts=0,
        context=ctx,
    )
    assert updated[0].smiles == canon_bad
    assert updated[0].provenance_status == "mismatch_flagged"


def test_unchanged_entities_not_reverified_by_full_oracle(primed_opsin, monkeypatch):
    full_calls = {"count": 0}
    reverify_labels: list[str] = []

    orig_full = ocsr_oracle.verify_entities_with_oracle
    orig_reverify = ocsr_oracle.reverify_entity_with_finding

    def _wrapped_full(*args, **kwargs):
        full_calls["count"] += 1
        return orig_full(*args, **kwargs)

    def _wrapped_reverify(ent, finding, *args, **kwargs):
        reverify_labels.append(ent.label)
        return orig_reverify(ent, finding, *args, **kwargs)

    monkeypatch.setattr(rdkit_validation, "verify_entities_with_oracle", _wrapped_full)
    monkeypatch.setattr(rdkit_validation, "reverify_entity_with_finding", _wrapped_reverify)

    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=GOOD_15)],
    )
    entities = [
        ChemicalEntity(label="15", smiles=BAD_15),
        ChemicalEntity(label="2", smiles="CCO"),
    ]
    validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context=RJC_CTX,
    )
    # Initial pass calls verify_entities_with_oracle once; retry loop only re-verifies changed "15"
    assert full_calls["count"] == 1
    assert reverify_labels == ["15"]

    # When nothing changes (rejected candidate), neither full nor reverify runs again
    full_calls["count"] = 0
    reverify_labels.clear()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="15", corrected_smiles=PARA_15)],
    )
    validate_and_correct_entities(
        entities=[
            ChemicalEntity(label="15", smiles=BAD_15),
            ChemicalEntity(label="2", smiles="CCO"),
        ],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context=RJC_CTX,
    )
    assert full_calls["count"] == 1
    assert reverify_labels == []


def test_prompt_allows_keeping_drawing_on_unrelated_prose():
    prompt = _read_rdkit_correction_prompt()
    assert "different compound" in prompt.lower()
    assert "keep the structure" in prompt.lower()
    assert "When correcting coordination complexes" not in prompt
    assert "central metal" not in prompt


def test_compose_rdkit_correction_prompt_gates_coordination_fragment() -> None:
    organic = _compose_rdkit_correction_prompt(False)
    coord = _compose_rdkit_correction_prompt(True)

    assert organic == _read_rdkit_correction_prompt()
    assert "When correcting coordination complexes" not in organic
    assert "central metal" not in organic
    assert coord.count("When correcting coordination complexes") == 1
    assert "central metal" in coord
    assert coord.count("[*+:1]") == 1


@pytest.mark.parametrize(
    ("profile_name", "expect_coordination"),
    [
        ("organic_molecules", False),
        ("coordination_complexes", True),
    ],
)
def test_rdkit_correction_prompt_is_profile_gated(
    profile_name: str, expect_coordination: bool
) -> None:
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="Cpd", corrected_smiles="CCO")]
    )
    validate_and_correct_entities(
        entities=[ChemicalEntity(label="Cpd", smiles="INVALID(((")],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        visual_domain_profile=resolve_visual_domain_profile(profile_name),
    )
    sys_prompt = client.generate_structured.call_args.kwargs.get("system_instruction", "")
    assert "Re-examine the image(s)" in sys_prompt
    if expect_coordination:
        assert sys_prompt.count("When correcting coordination complexes") == 1
        assert "central metal" in sys_prompt
    else:
        assert "When correcting coordination complexes" not in sys_prompt
        assert "central metal" not in sys_prompt


def test_pipeline_summary_mismatch_flagged_smiles_field():
    s = PipelineSummary()
    assert s.mismatch_flagged_smiles == 0
    s_loaded = PipelineSummary.model_validate({"total_placeholders": 2})
    assert s_loaded.mismatch_flagged_smiles == 0
    s_set = PipelineSummary(mismatch_flagged_smiles=3)
    assert s_set.mismatch_flagged_smiles == 3


def test_dead_formula_helper_removed():
    assert not hasattr(rdkit_validation, "_formula_of_agrees_with")


def test_trust_drawing_disables_deterministic_override(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(
                label="37",
                corrected_smiles=BAD_37,
                trust_drawing=True,
                prose_conflict_reason="Heading 37 in prose belongs to another derivative",
            )
        ],
    )
    entities = [ChemicalEntity(label="37", smiles=BAD_37)]
    _, canon_bad, _ = validate_and_canonicalize(BAD_37)
    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context=CTX_37,
    )
    assert updated[0].smiles == canon_bad
    assert updated[0].provenance_status == "mismatch_flagged"
    assert "deterministic override skipped" in (updated[0].oracle_notes or "")
    assert "Heading 37 in prose" in (updated[0].oracle_notes or "")
    _, canon_37, _ = validate_and_canonicalize(SMI_37)
    assert canon_37 not in replacements.values()


def test_deterministic_override_blocked_by_chembl_issue(primed_opsin, monkeypatch):
    monkeypatch.setattr(
        rdkit_validation,
        "check_chembl_structure",
        lambda _mol: ["Severe ChEMBL valence problem"],
    )
    entities = [ChemicalEntity(label="37", smiles=BAD_37)]
    _, canon_bad, _ = validate_and_canonicalize(BAD_37)
    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=None,
        config=_default_config(),
        max_attempts=0,
        context=CTX_37,
    )
    assert updated[0].smiles == canon_bad
    assert updated[0].provenance_status == "mismatch_flagged"


def test_chembl_only_flag_rejects_worsened_and_accepts_improved(no_opsin, monkeypatch):
    _, canon_c = validate_and_canonicalize("CCO")[:2]
    _, canon_worse = validate_and_canonicalize("CCC")[:2]
    _, canon_better = validate_and_canonicalize("CC(=O)O")[:2]

    def _fake_chembl(mol):
        from rdkit import Chem

        smi = Chem.MolToSmiles(mol)
        if smi == canon_c:
            return [(6, "initial issue")]
        if smi == canon_worse:
            return [(7, "worse severity")]
        return []

    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure_detailed", _fake_chembl)
    monkeypatch.setattr(rdkit_validation, "check_chembl_structure_detailed", _fake_chembl)

    client_worse = MagicMock()
    client_worse.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles=canon_worse)],
    )
    updated_w, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=canon_c)],
        crop_paths=[],
        client=client_worse,
        config=_default_config(),
        max_attempts=1,
        context="",
    )
    assert updated_w[0].smiles == canon_c
    assert "ChEMBL issues worsened" in (updated_w[0].oracle_notes or "")

    client_better = MagicMock()
    client_better.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles=canon_better)],
    )
    updated_b, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=canon_c)],
        crop_paths=[],
        client=client_better,
        config=_default_config(),
        max_attempts=1,
        context="",
    )
    assert updated_b[0].smiles == canon_better
    assert updated_b[0].provenance_status == "unverified_valid"


def test_invalid_markush_corrected_to_concrete_recomputes_oracle_finding(primed_opsin):
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="37", corrected_smiles=SMI_37)],
    )
    entities = [ChemicalEntity(label="37", smiles="[*:1]c1ccc(BROKEN((((")]
    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context=CTX_37,
    )
    _, canon_37, _ = validate_and_canonicalize(SMI_37)
    assert updated[0].smiles == canon_37
    assert updated[0].provenance_status == "verified_exact"


def test_attachment_points_synced_on_correction(no_opsin):
    from ae.ingestion.parsers.gemini.schemas import AttachmentPoint

    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(
                label="m1",
                corrected_smiles="[*:1]c1ccc(Cl)cc1",
                attachment_points=[AttachmentPoint(placeholder="[*:1]", variable="R1")],
            )
        ],
    )
    entities = [
        ChemicalEntity(
            label="m1",
            smiles="[*:1]c1ccc(BROKEN((",
            attachment_points=[AttachmentPoint(placeholder="[*:1]", variable="R_old")],
        )
    ]
    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
    )
    assert updated[0].smiles_valid is True
    assert len(updated[0].attachment_points) == 1
    assert updated[0].attachment_points[0].variable == "R1"


def test_markush_empty_attachment_points_retry_clears_mismatch_with_same_smiles(no_opsin):
    from ae.ingestion.parsers.gemini.schemas import AttachmentPoint

    mk = "[*:1]c1ccc(Cl)cc1"
    _, canon_mk, _ = validate_and_canonicalize(mk)
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(
                label="13-27",
                corrected_smiles=canon_mk,
                attachment_points=[
                    AttachmentPoint(
                        placeholder="[*:1]",
                        variable="R1",
                        attachment_type="ring_variable",
                    )
                ],
            )
        ],
    )
    entities = [ChemicalEntity(label="13-27", smiles=canon_mk, attachment_points=[])]
    updated, replacements = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=2,
    )
    assert client.generate_structured.call_count == 1
    assert updated[0].smiles == canon_mk
    assert updated[0].provenance_status == "unverified_valid"
    assert updated[0].oracle_notes is None
    assert len(updated[0].attachment_points) == 1
    assert updated[0].attachment_points[0].attachment_type == "ring_variable"
    assert replacements == {}


def test_markush_core_mismatch_retry_and_no_deterministic_override(primed_opsin):
    from ae.ingestion.parsers.gemini.schemas import AttachmentPoint

    bad_mk = "O=C(c1cccnc1)n1c(-c2cn(-c3ccccc3)nc2-c2ccc([*:4])cc2)nc2ccccc21"
    good_mk = "O=C(c1ccncc1)n1c(-c2cn(-c3ccccc3)nc2-c2ccc([*:4])cc2)nc2ccccc21"
    aps = [AttachmentPoint(placeholder="[*:4]", variable="R4", attachment_type="ring_variable")]

    # First attempt proposes another bad 3-pyridyl candidate -> rejected by prose gate;
    # second attempt returns 4-pyridyl -> accepted and cleared.
    client = MagicMock()
    client.generate_structured.side_effect = [
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(
                    label="37",
                    corrected_smiles="O=C(c1cccnc1)n1c(-c2cn(-c3ccccc3)nc2-c2ccc([*:4])c(F)c2)nc2ccccc21",
                    attachment_points=aps,
                )
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(
                    label="37",
                    corrected_smiles=good_mk,
                    attachment_points=aps,
                )
            ]
        ),
    ]
    entities = [ChemicalEntity(label="37", smiles=bad_mk, attachment_points=aps)]
    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=2,
        context=CTX_37,
    )
    assert client.generate_structured.call_count == 2
    first_prompt = client.generate_structured.call_args_list[0][0][0][-1]
    assert "expected series member structures from prose" in first_prompt
    _, canon_good, _ = validate_and_canonicalize(good_mk)
    assert updated[0].smiles == canon_good
    assert updated[0].provenance_status == "unverified_valid"

    # Deterministic override must NEVER apply to Markush entities even if max_attempts=0
    ent_no_override = ChemicalEntity(label="37", smiles=bad_mk, attachment_points=aps)
    _, canon_bad, _ = validate_and_canonicalize(bad_mk)
    updated_no, _ = validate_and_correct_entities(
        entities=[ent_no_override],
        crop_paths=[],
        client=None,
        config=_default_config(),
        max_attempts=0,
        context=CTX_37,
    )
    assert updated_no[0].smiles == canon_bad
    assert updated_no[0].provenance_status == "mismatch_flagged"
    assert "overridden" not in (updated_no[0].oracle_notes or "")


def test_dummy_atom_charge_syntax_normalized_before_map_colon():
    complex_smiles = "[C-]#[O+].[C-]#[O+].[C-]#[O+].C1CSCCSCCS1.[*:1+]"
    valid, canonical, err = validate_and_canonicalize(
        complex_smiles, allow_coordination_complexes=True
    )
    assert valid is True
    assert "[*+:1]" in canonical
    assert "[*:1+]" not in canonical
    assert err is None

    for smi in ("[*:1]", "[*+:1]", "[*+2:1]", "[*-:1]", "CCO"):
        assert rdkit_validation._normalize_dummy_atom_charge_syntax(smi) == smi
    assert (
        rdkit_validation._normalize_dummy_atom_charge_syntax("[*:1+]") == "[*+:1]"
    )
    assert (
        rdkit_validation._normalize_dummy_atom_charge_syntax("[*:1+2]") == "[*+2:1]"
    )
    assert (
        rdkit_validation._normalize_dummy_atom_charge_syntax("[*:1-]") == "[*-:1]"
    )
    assert validate_and_canonicalize("[*:1]", allow_coordination_complexes=True) == (
        True,
        "[*:1]",
        None,
    )
    assert validate_and_canonicalize("[*+:1]", allow_coordination_complexes=True) == (
        True,
        "[*+:1]",
        None,
    )


def test_correction_rejects_candidate_dropping_metal_center(no_opsin):
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1.C(C)(C)(C)(C)(C)"
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, replacements = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=old_smiles)],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == old_smiles
    assert ent.smiles_valid is False
    assert "metal_loss" in (ent.oracle_notes or "")
    assert replacements == {}
    assert client.generate_structured.call_count == 1


def test_correction_metal_loss_gate_inactive_without_coordination_flag(no_opsin):
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1.C(C)(C)(C)(C)(C)"
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=False,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=old_smiles)],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == "CCO"
    assert ent.smiles_valid is True
    assert "metal_loss" not in (ent.oracle_notes or "")


def test_correction_metal_loss_gate_allows_metal_free_origin(no_opsin):
    old_smiles = "C(C)(C)(C)(C)(C)"
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCCCCC(=O)O")],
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
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == "CCCCCC(=O)O"
    assert ent.smiles_valid is True
    assert "metal_loss" not in (ent.oracle_notes or "")


def test_deterministic_override_rejects_metal_center_loss(monkeypatch):
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1.C(C)(C)(C)(C)(C)"
    finding = OracleFinding(
        label="1",
        provenance_status="mismatch_flagged",
        passed=False,
        expected_smiles="N1CCNCCNCC1",
        connectivity_conflict=True,
    )
    monkeypatch.setattr(
        rdkit_validation,
        "_call_verify_oracle",
        lambda entities, **kwargs: [finding],
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    ent = ChemicalEntity(label="1", smiles=old_smiles)
    updated, replacements = validate_and_correct_entities(
        entities=[ent],
        crop_paths=[],
        client=None,
        config=_default_config(),
        max_attempts=0,
        context="",
        visual_domain_profile=profile,
    )
    result = updated[0]
    assert result.smiles == old_smiles
    assert result.smiles_valid is False
    assert replacements == {}
    assert "overridden from prose IUPAC heading" not in (result.oracle_notes or "")


@pytest.mark.parametrize(
    ("smiles", "expected_fragment"),
    [
        ("CC???", "???"),
        ("O[H]...[O-]", "..."),
        ("C1CC", "unclosed ring"),
        ("C[N+](C)(C)(C)C", "valence"),
    ],
)
def test_validate_and_canonicalize_reports_concrete_rdkit_error(
    smiles: str, expected_fragment: str
) -> None:
    valid, _canonical, err = validate_and_canonicalize(smiles)
    assert valid is False
    assert expected_fragment.lower() in (err or "").lower()


def test_validate_and_canonicalize_parallel_diagnostics_are_isolated() -> None:
    """Concurrent Stage 04 workers must not mix or lose RDKit diagnostics."""
    cases = [
        ("C1CC", "unclosed ring for input: 'C1CC'"),
        ("C2CC", "unclosed ring for input: 'C2CC'"),
        ("C3CC", "unclosed ring for input: 'C3CC'"),
        ("C12CC", "unclosed ring for input: 'C12CC'"),
        ("C(CC", "extra open parentheses while parsing: C(CC"),
        ("C(CN", "extra open parentheses while parsing: C(CN"),
        ("CC[N+](C)(C)(C)C", "Explicit valence for atom # 2 N, 5"),
        ("CCC[N+](C)(C)(C)C", "Explicit valence for atom # 3 N, 5"),
    ]
    expected_fragments = [fragment for _, fragment in cases]
    barrier = threading.Barrier(len(cases))

    def _worker(index: int) -> list[str]:
        smiles, expected = cases[index]
        foreign = [frag for i, frag in enumerate(expected_fragments) if i != index]
        failures: list[str] = []
        barrier.wait()
        for _ in range(25):
            valid, _canonical, err = validate_and_canonicalize(
                smiles, allow_coordination_complexes=True
            )
            error = err or ""
            if valid is not False:
                failures.append(f"{smiles}: unexpectedly valid")
            if not error:
                failures.append(f"{smiles}: empty diagnostic")
                break
            if "SMILES parse error:" in error:
                failures.append(f"{smiles}: generic fallback {error!r}")
            if expected not in error:
                failures.append(f"{smiles}: missing {expected!r} in {error!r}")
            leaked = [frag for frag in foreign if frag in error]
            if leaked:
                failures.append(f"{smiles}: foreign diagnostics {leaked!r} in {error!r}")
            if len(failures) >= 3:
                break
        return failures

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cases)) as executor:
        failures = [
            failure
            for worker_failures in executor.map(_worker, range(len(cases)))
            for failure in worker_failures
        ]
    assert failures == []


def test_rdkit_global_lock_serializes_disable_log_and_capture(monkeypatch) -> None:
    """Workers sharing process-global RDKit logs must not reset logs during a capture."""
    from rdkit import Chem, rdBase

    from ae.core.schema.domain_validators import chemistry as chemistry_validators

    validate_smiles = chemistry_validators.validate_smiles
    chemistry_validators._canonicalize_smiles_cached.cache_clear()
    monkeypatch.setattr(chemistry_validators, "_RDKIT_LOGS_DISABLED", False)

    disable_calls: list[str] = []
    disable_calls_lock = threading.Lock()
    original_disable_log = rdBase.DisableLog

    def _counting_disable_log(name: str) -> None:
        with disable_calls_lock:
            disable_calls.append(name)
        original_disable_log(name)

    monkeypatch.setattr(rdBase, "DisableLog", _counting_disable_log)

    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None

    cases = [
        ("C1CC", "unclosed ring for input: 'C1CC'"),
        ("C2CC", "unclosed ring for input: 'C2CC'"),
        ("C3CC", "unclosed ring for input: 'C3CC'"),
        ("C12CC", "unclosed ring for input: 'C12CC'"),
        ("C(CC", "extra open parentheses while parsing: C(CC"),
        ("C(CN", "extra open parentheses while parsing: C(CN"),
        ("CC[N+](C)(C)(C)C", "Explicit valence for atom # 2 N, 5"),
        ("CCC[N+](C)(C)(C)C", "Explicit valence for atom # 3 N, 5"),
    ]
    expected_fragments = [fragment for _, fragment in cases]
    barrier = threading.Barrier(8)

    def _worker(worker_idx: int) -> list[str]:
        smiles, expected = cases[worker_idx % len(cases)]
        foreign = [
            fragment
            for idx, fragment in enumerate(expected_fragments)
            if idx != worker_idx % len(cases)
        ]
        failures: list[str] = []
        barrier.wait()
        for iteration in range(6):
            try:
                diagnostic = rdkit_validation._diagnose_rdkit_parse_failure(smiles)
                if not diagnostic:
                    failures.append(f"{smiles}: empty diagnostic")
                if expected not in diagnostic:
                    failures.append(f"{smiles}: missing {expected!r} in {diagnostic!r}")
                leaked = [fragment for fragment in foreign if fragment in diagnostic]
                if leaked:
                    failures.append(f"{smiles}: foreign diagnostics {leaked!r} in {diagnostic!r}")

                valid_smiles = "C" * (worker_idx * 17 + iteration + 1) + "O"
                valid_result = validate_smiles(valid_smiles)
                if not valid_result.valid:
                    failures.append(
                        f"{valid_smiles}: unexpectedly invalid ({valid_result.error!r})"
                    )

                invalid_smiles = f"C%{10 + worker_idx * 7 + iteration}CC"
                invalid_result = validate_smiles(invalid_smiles)
                if invalid_result.valid:
                    failures.append(f"{invalid_smiles}: unexpectedly valid")
                elif "invalid SMILES syntax or valence" not in (invalid_result.error or ""):
                    failures.append(
                        f"{invalid_smiles}: unexpected error {invalid_result.error!r}"
                    )

                chembl_issues = ocsr_oracle.check_chembl_structure_detailed(mol)
                if not isinstance(chembl_issues, list):
                    failures.append(f"{smiles}: unexpected ChEMBL result {chembl_issues!r}")
            except Exception as exc:
                failures.append(f"{smiles}: worker exception {exc!r}")
            if len(failures) >= 3:
                break
        return failures

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        failures = [
            failure
            for worker_failures in executor.map(_worker, range(8))
            for failure in worker_failures
        ]
    assert failures == []
    assert disable_calls.count("rdApp.error") == 1
    assert disable_calls.count("rdApp.warning") == 1
    assert len(disable_calls) == 2


def test_render_smiles_to_pil_serializes_fitz_svg_access(monkeypatch) -> None:
    """Concurrent SVG fallback renders must not enter MuPDF's global context together."""
    import time

    import pymupdf
    from rdkit.Chem import Draw
    from rdkit.Chem.Draw import rdMolDraw2D

    def _fail_cairo(*args, **kwargs):
        raise RuntimeError("Cairo disabled for SVG fallback test")

    def _fail_mol_to_image(*args, **kwargs):
        raise RuntimeError("Draw.MolToImage disabled for SVG fallback test")

    monkeypatch.setattr(rdMolDraw2D, "MolDraw2DCairo", _fail_cairo)
    monkeypatch.setattr(Draw, "MolToImage", _fail_mol_to_image)

    state_lock = threading.Lock()
    active = 0
    max_concurrent = 0
    real_open = pymupdf.open

    def _tracked_open(*args, **kwargs):
        nonlocal active, max_concurrent
        assert not rdkit_validation._RDKIT_CAPTURE_LOCK._is_owned()
        with state_lock:
            active += 1
            max_concurrent = max(max_concurrent, active)
        try:
            # Widen the race window so concurrent entries are detected deterministically.
            time.sleep(0.03)
            return real_open(*args, **kwargs)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(pymupdf, "open", _tracked_open)

    workers = 4
    barrier = threading.Barrier(workers)

    def _render(index: int):
        barrier.wait(timeout=5)
        return rdkit_validation._render_smiles_to_pil("CCO", size=(120, 120))

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        images = list(executor.map(_render, range(workers)))

    assert max_concurrent == 1
    for img in images:
        assert img is not None
        assert img.mode == "RGB"
        assert img.size == (120, 120)
        img.close()


def test_render_smiles_to_pil_locks_rdkit_outside_fitz_and_pil(monkeypatch) -> None:
    """RDKit render runs under the capture lock; MuPDF and PIL decoding do not."""
    import pymupdf
    from PIL import Image as PILImage
    from rdkit.Chem import Draw, rdCoordGen
    from rdkit.Chem.Draw import rdMolDraw2D

    lock = rdkit_validation._RDKIT_CAPTURE_LOCK
    fitz_lock = rdkit_validation.FITZ_LOCK

    def _fail_cairo(*args, **kwargs):
        raise RuntimeError("Cairo disabled for lock-scope test")

    def _fail_mol_to_image(*args, **kwargs):
        raise RuntimeError("Draw.MolToImage disabled for lock-scope test")

    monkeypatch.setattr(rdMolDraw2D, "MolDraw2DCairo", _fail_cairo)
    monkeypatch.setattr(Draw, "MolToImage", _fail_mol_to_image)

    add_coords_states: list[bool] = []
    real_add_coords = rdCoordGen.AddCoords

    def _tracked_add_coords(*args, **kwargs):
        add_coords_states.append(lock._is_owned())
        return real_add_coords(*args, **kwargs)

    monkeypatch.setattr(rdCoordGen, "AddCoords", _tracked_add_coords)

    real_open = pymupdf.open
    fitz_open_states: list[tuple[bool, bool]] = []

    def _tracked_fitz_open(*args, **kwargs):
        fitz_open_states.append((lock._is_owned(), fitz_lock._is_owned()))
        return real_open(*args, **kwargs)

    monkeypatch.setattr(pymupdf, "open", _tracked_fitz_open)

    real_image_open = PILImage.open
    image_open_states: list[tuple[bool, bool]] = []

    def _tracked_image_open(*args, **kwargs):
        image_open_states.append((lock._is_owned(), fitz_lock._is_owned()))
        return real_image_open(*args, **kwargs)

    monkeypatch.setattr(PILImage, "open", _tracked_image_open)

    img = rdkit_validation._render_smiles_to_pil("CCO", size=(120, 120))
    assert img is not None
    assert img.mode == "RGB"
    img.close()

    assert add_coords_states and all(add_coords_states)
    assert fitz_open_states == [(False, True)]
    assert image_open_states
    assert all(not rdkit_owned and not fitz_owned for rdkit_owned, fitz_owned in image_open_states)


def test_smiles_text_has_metal_handles_unknown_element_under_lock(monkeypatch) -> None:
    from rdkit import Chem

    lock = rdkit_validation._RDKIT_CAPTURE_LOCK
    real_table = Chem.GetPeriodicTable()
    lock_states: list[bool] = []

    class _TrackedTable:
        def GetAtomicNumber(self, symbol: str) -> int:
            lock_states.append(lock._is_owned())
            return real_table.GetAtomicNumber(symbol)

    tracked_table = _TrackedTable()
    monkeypatch.setattr(Chem, "GetPeriodicTable", lambda: tracked_table)

    assert rdkit_validation._smiles_text_has_metal("[Me]") is False
    assert rdkit_validation._smiles_text_has_metal("[Fe]") is True
    assert lock_states == [True, True]


def test_last_resort_override_calc_formula_uses_rdkit_lock(primed_opsin, monkeypatch) -> None:
    from rdkit.Chem import rdMolDescriptors

    lock = rdkit_validation._RDKIT_CAPTURE_LOCK
    lock_states: list[bool] = []
    real_calc_formula = rdMolDescriptors.CalcMolFormula

    def _tracked_calc_formula(mol, *args, **kwargs):
        lock_states.append(lock._is_owned())
        return real_calc_formula(mol, *args, **kwargs)

    monkeypatch.setattr(rdMolDescriptors, "CalcMolFormula", _tracked_calc_formula)

    entities = [ChemicalEntity(label="37", smiles=BAD_37)]
    updated, _ = validate_and_correct_entities(
        entities=entities,
        crop_paths=[],
        client=None,
        config=_default_config(),
        max_attempts=0,
        context=CTX_37,
    )

    assert updated[0].smiles == validate_and_canonicalize(SMI_37)[1]
    assert lock_states and all(lock_states)


def test_rdkit_capture_lock_isolates_capture_from_render_and_metal_workers(
    monkeypatch,
) -> None:
    """Concurrent render/metal calls must not leak RDKit logs into another worker's capture."""
    import time

    from rdkit import Chem
    from rdkit.Chem import rdCoordGen

    lock = rdkit_validation._RDKIT_CAPTURE_LOCK
    capture_ready = threading.Event()
    release_capture = threading.Event()
    real_mol_from_smiles = Chem.MolFromSmiles

    def _blocking_mol_from_smiles(smiles: str, *args, **kwargs):
        if smiles == "C1CC" and threading.current_thread().name == "capture-worker":
            capture_ready.set()
            assert release_capture.wait(timeout=5), "capture worker was not released"
        return real_mol_from_smiles(smiles, *args, **kwargs)

    monkeypatch.setattr(Chem, "MolFromSmiles", _blocking_mol_from_smiles)

    render_lock_states: list[bool] = []
    real_add_coords = rdCoordGen.AddCoords

    def _tracked_add_coords(*args, **kwargs):
        owned = lock._is_owned()
        render_lock_states.append(owned)
        if not owned:
            # Reproduce a cross-thread RDKit error if rendering bypasses the lock.
            real_mol_from_smiles("C2CC")
        return real_add_coords(*args, **kwargs)

    monkeypatch.setattr(rdCoordGen, "AddCoords", _tracked_add_coords)

    capture_result: dict[str, str] = {}
    failures: list[str] = []
    started_count = 0
    started_lock = threading.Lock()
    all_started = threading.Event()
    worker_count = 8

    def _mark_started() -> None:
        nonlocal started_count
        with started_lock:
            started_count += 1
            if started_count == worker_count:
                all_started.set()

    def _capture_worker() -> None:
        try:
            capture_result["diagnostic"] = rdkit_validation._diagnose_rdkit_parse_failure(
                "C1CC"
            )
        except Exception as exc:
            failures.append(f"capture: {exc!r}")

    def _other_worker(index: int):
        _mark_started()
        if index % 2 == 0:
            return "metal", rdkit_validation._smiles_text_has_metal("[Me]")
        return "render", rdkit_validation._render_smiles_to_pil("CCO", size=(64, 64))

    capture_thread = threading.Thread(target=_capture_worker, name="capture-worker")
    capture_thread.start()
    assert capture_ready.wait(timeout=5), "capture worker did not reach the capture"

    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
            futures = [executor.submit(_other_worker, i) for i in range(worker_count)]
            assert all_started.wait(timeout=5), "worker tasks did not start"
            # Give pre-fix workers time to run inside the active capture window.
            time.sleep(0.08)
            release_capture.set()
            for future in futures:
                results.append(future.result(timeout=10))
    finally:
        release_capture.set()
        capture_thread.join(timeout=5)

    assert not capture_thread.is_alive()
    assert failures == []
    assert render_lock_states and all(render_lock_states)
    diagnostic = capture_result.get("diagnostic", "")
    assert "unclosed ring for input: 'C1CC'" in diagnostic
    assert "Element 'Me' not found" not in diagnostic
    assert "C2CC" not in diagnostic
    assert "Post-condition Violation" not in diagnostic

    for kind, value in results:
        if kind == "metal":
            assert value is False
        else:
            assert value is not None
            assert value.mode == "RGB"
            value.close()


def test_coordination_validation_returns_specific_peripheral_nonmetal_error() -> None:
    smiles = "[Tc](=O)(Cl)(Cl)(Cl)(Cl)(Cl)CN(C)(C)(C)C"
    mol, parse_error = ocsr_oracle._parse_oracle_mol_with_error(
        smiles, allow_coordination_complexes=True
    )
    assert mol is None
    assert "invalid non-metal valence without a metal neighbor" in (parse_error or "")
    assert "atom #8 N" in (parse_error or "")

    valid, _canonical, err = validate_and_canonicalize(
        smiles, allow_coordination_complexes=True
    )
    assert valid is False
    assert "invalid non-metal valence without a metal neighbor" in (err or "")
    assert "atom #8 N" in (err or "")


def test_coordination_parse_preserves_organic_fragment_kekulize_error() -> None:
    smiles = "[Re](<-C#O).c1cccc1"
    mol, parse_error = ocsr_oracle._parse_oracle_mol_with_error(
        smiles, allow_coordination_complexes=True
    )
    assert mol is None
    message = parse_error or ""
    assert "invalid organic fragment in coordination SMILES" in message
    assert "kekul" in message.lower()
    assert "invalid SMILES syntax or valence" not in message
    assert "explicit valence for atom # 2 o" not in message.lower()

    assert rdkit_validation._has_specific_parse_error(message) is True
    assert (
        rdkit_validation._has_specific_parse_error(
            "coordination SMILES sanitization failed: boom"
        )
        is True
    )
    assert (
        rdkit_validation._has_specific_parse_error(
            "invalid SMILES syntax or valence: 'C1CC'"
        )
        is False
    )


def test_validate_and_canonicalize_impl_skips_generic_diagnosis_for_specific_parse_error(
    monkeypatch,
) -> None:
    smiles = "[Re](<-C#O).c1cccc1"
    diagnose_calls: list[str] = []

    def _record_diagnose(candidate: str) -> str:
        diagnose_calls.append(candidate)
        return "GENERIC"

    monkeypatch.setattr(
        rdkit_validation, "_diagnose_rdkit_parse_failure", _record_diagnose
    )

    valid, canonical, error, used_fallback = (
        rdkit_validation._validate_and_canonicalize_impl(
            smiles, allow_coordination_complexes=True
        )
    )

    assert valid is False
    assert canonical == smiles
    assert used_fallback is False
    assert diagnose_calls == []
    message = error or ""
    assert "RDKit parse failed: invalid organic fragment in coordination SMILES" in message
    assert "kekul" in message.lower()
    assert "explicit valence for atom # 2 o" not in message.lower()


def test_coordination_syntax_correction_preserves_configured_thinking_level(no_opsin) -> None:
    cfg = IngestionConfig(
        stages=IngestionStagesConfig(
            parse_visuals=ParseVisualsStagesConfig(
                molecule=MoleculeExtractStageConfig(
                    model=StageModelConfig(thinking_level="medium"),
                )
            )
        )
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=False,
    )
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")],
    )
    validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles="C1CC")],
        crop_paths=[],
        client=client,
        config=cfg,
        max_attempts=1,
        visual_domain_profile=profile,
    )
    assert client.generate_structured.call_args.kwargs["thinking_level"] == "medium"


def test_evaluate_roundtrip_accepts_valid_coordination_classes_without_demetallation_gate() -> None:
    old = "[Tc](=O)(=O)(=O)N1CCNCCNCC1"
    candidates = (
        "[C-]#[O+]->[Tc]12(<-[C-]#[O+])(<-[C-]#[O+])<-NC(Cc3c[nH]cn->1c3)C(=O)O2",
        "CC1=N(O)[Tc](=O)(N(O)=C1C(C)(C)N1CC(C)(C)CN(C2(C)C)[Tc]=O)(N2)1",
        "[Fe]123456789(<-c%10c1c2c3c4%10)<-c1c5c6c7c8c91.F[P-](F)(F)(F)(F)F",
        "[O]=[Tc](=[O])(=[O])[O-]",
    )
    kwargs = dict(
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        finding=None,
    )
    ent = ChemicalEntity(label="1", smiles=old, smiles_valid=True)

    for candidate in candidates:
        outcome, _new_can, note, _used_fallback = rdkit_validation._evaluate_roundtrip_candidate(
            ent, candidate, "valid coordination correction", **kwargs
        )
        assert outcome == "accepted", f"{candidate!r} rejected: {note}"


def test_evaluate_roundtrip_rejects_nonmetal_valence_without_metal_neighbor() -> None:
    ent = ChemicalEntity(label="1", smiles="[Tc](=O)(=O)(=O)N1CCNCCNCC1", smiles_valid=True)
    outcome, _new_can, note, _used_fallback = rdkit_validation._evaluate_roundtrip_candidate(
        ent,
        "N(C)(C)(C)C",
        "bad candidate",
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        finding=None,
    )
    assert outcome == "invalid"
    assert "valence" in note.lower()


def test_evaluate_roundtrip_does_not_demetallate_without_coordination_profile(
    monkeypatch,
) -> None:
    import ae.core.schema.domain_tools.chemistry as domain_chemistry

    called = False

    def _forbidden(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("demetallate_coordination_smiles must not be called")

    monkeypatch.setattr(domain_chemistry, "demetallate_coordination_smiles", _forbidden)
    ent = ChemicalEntity(label="1", smiles="CCCO", smiles_valid=True)
    outcome, _new_can, _note, _used_fallback = rdkit_validation._evaluate_roundtrip_candidate(
        ent,
        "CCO",
        "chain corrected",
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=False,
        finding=None,
    )
    assert outcome == "accepted"
    assert called is False


def test_dative_ring_fallback_is_used_only_after_primary_parse_fails(monkeypatch) -> None:
    # D-like teboroxime closure syntax: parentheses around dative ring labels are rejected
    # by the primary parse but produce a valid graph once normalized.
    raw = (
        "[C-]#[O+]->[*+:1]12(<-[C-]#[O+])(<-[C-]#[O+])"
        "<-S3CCS(->1)CCS(->2)CC3"
    )
    cleaned = (
        "[C-]#[O+]->[*+:1]12(<-[C-]#[O+])(<-[C-]#[O+])"
        "<-S3CCS->1CCS->2CC3"
    )
    calls: list[str] = []
    original = rdkit_validation._normalize_coordination_dative_ring_syntax

    def _spy(value: str) -> str:
        calls.append(value)
        return original(value)

    monkeypatch.setattr(
        rdkit_validation, "_normalize_coordination_dative_ring_syntax", _spy
    )

    valid, canonical, err = validate_and_canonicalize(
        raw, allow_coordination_complexes=True
    )
    assert valid is True
    assert err is None
    assert len(calls) == 1
    assert "->1" in canonical and "->2" in canonical
    assert "(->" not in canonical
    from ae.core.schema.domain_tools.chemistry import demetallate_coordination_smiles

    demetallated = demetallate_coordination_smiles(canonical)
    assert demetallated["status"] == "ok"
    assert "C1CSCCSCCS1" in str(demetallated.get("smiles") or "")

    calls.clear()
    valid, _canonical, _err = validate_and_canonicalize(
        cleaned, allow_coordination_complexes=True
    )
    assert valid is True
    assert calls == []

    calls.clear()
    valid, _canonical, _err = validate_and_canonicalize(raw)
    assert valid is False
    assert calls == []

    assert rdkit_validation._normalize_coordination_dative_ring_syntax(
        "C1CC(->2)CC(<-3)C1"
    ) == "C1CC->2CC<-3C1"


def test_dative_ring_fallback_candidate_is_forced_into_vicor(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    smiles = "[Tc]1CCN->1"
    ent = ChemicalEntity(label="1", smiles=smiles, smiles_valid=True)
    assert rdkit_validation._is_roundtrip_risky_molecule(
        smiles,
        min_chain_carbons=6,
        min_heavy_atoms=35,
        allow_coordination_complexes=True,
    ) is False
    rdkit_validation._mark_dative_ring_fallback(ent)

    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[VisualRoundTripItem(label="1", matches_drawing=True)]
    )

    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="unverified_risky",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
    )
    assert client.generate_structured.call_count == 1


def test_dative_ring_fallback_survives_rdkit_correction_and_reverify(
    no_opsin, monkeypatch, tmp_path
) -> None:
    from PIL import Image

    raw = "[Tc]1CCN(->1)"
    corrected_raw = "[Tc]1CCC(->1)"
    _, old_can, _, old_fb = rdkit_validation._validate_and_canonicalize_impl(
        raw, allow_coordination_complexes=True
    )
    _, cand_can, _, cand_fb = rdkit_validation._validate_and_canonicalize_impl(
        corrected_raw, allow_coordination_complexes=True
    )
    assert old_fb is True
    assert cand_fb is True

    def _fake_chembl(mol, *_args, **_kwargs):
        from rdkit import Chem

        smi = Chem.MolToSmiles(mol)
        return ["Severe ChEMBL valence problem"] if smi == old_can else []

    def _fake_chembl_detailed(mol, *_args, **_kwargs):
        from rdkit import Chem

        smi = Chem.MolToSmiles(mol)
        return [(6, "initial issue")] if smi == old_can else []

    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure", _fake_chembl)
    monkeypatch.setattr(rdkit_validation, "check_chembl_structure", _fake_chembl)
    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure_detailed", _fake_chembl_detailed)
    monkeypatch.setattr(
        rdkit_validation, "check_chembl_structure_detailed", _fake_chembl_detailed
    )

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    client = MagicMock()
    client.generate_structured.side_effect = [
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(label="1", corrected_smiles=corrected_raw)
            ]
        ),
        VisualRoundTripResponse(
            items=[VisualRoundTripItem(label="1", matches_drawing=True)]
        ),
    ]
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=raw)],
        crop_paths=[crop],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == cand_can
    assert ent.provenance_status == "unverified_valid"
    assert rdkit_validation._has_dative_ring_fallback_note(ent)
    assert rdkit_validation._DATIVE_RING_FALLBACK_NOTE in (ent.oracle_notes or "")
    assert client.generate_structured.call_count == 2
    assert [
        call.kwargs.get("stage_name")
        for call in client.generate_structured.call_args_list
    ] == ["rdkit_correction", "visual_roundtrip_check"]


def test_dative_ring_fallback_note_cleared_when_replaced_by_plain_smiles(
    no_opsin, monkeypatch
) -> None:
    raw = "[Tc]1CCN(->1)"
    corrected = "[Tc]1CCNCC1"
    _, old_can, _, old_fb = rdkit_validation._validate_and_canonicalize_impl(
        raw, allow_coordination_complexes=True
    )
    _, corrected_can, _, corrected_fb = rdkit_validation._validate_and_canonicalize_impl(
        corrected, allow_coordination_complexes=True
    )
    assert old_fb is True
    assert corrected_fb is False

    def _fake_chembl(mol, *_args, **_kwargs):
        from rdkit import Chem

        smi = Chem.MolToSmiles(mol)
        return ["Severe ChEMBL valence problem"] if smi == old_can else []

    def _fake_chembl_detailed(mol, *_args, **_kwargs):
        from rdkit import Chem

        smi = Chem.MolToSmiles(mol)
        return [(6, "initial issue")] if smi == old_can else []

    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure", _fake_chembl)
    monkeypatch.setattr(rdkit_validation, "check_chembl_structure", _fake_chembl)
    monkeypatch.setattr(ocsr_oracle, "check_chembl_structure_detailed", _fake_chembl_detailed)
    monkeypatch.setattr(
        rdkit_validation, "check_chembl_structure_detailed", _fake_chembl_detailed
    )

    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles=corrected)],
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, _ = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=raw)],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == corrected_can
    assert ent.provenance_status == "unverified_valid"
    assert not rdkit_validation._has_dative_ring_fallback_note(ent)
    assert rdkit_validation._DATIVE_RING_FALLBACK_NOTE not in (ent.oracle_notes or "")


def test_evaluate_roundtrip_candidate_marks_dative_fallback() -> None:
    _, old_can, _, _ = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCN(->1)", allow_coordination_complexes=True
    )
    _, cand_can, _, cand_fb = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCC(->1)", allow_coordination_complexes=True
    )
    assert cand_fb is True

    ent = ChemicalEntity(label="1", smiles=old_can, smiles_valid=True)
    outcome, new_can, note, used_fallback = rdkit_validation._evaluate_roundtrip_candidate(
        ent,
        "[Tc]1CCC(->1)",
        "test discrepancy",
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        finding=None,
    )
    assert outcome == "accepted"
    assert new_can == cand_can
    assert note == ""
    assert used_fallback is True
    assert not rdkit_validation._has_dative_ring_fallback_note(ent)

    ent_no_coord = ChemicalEntity(label="2", smiles=old_can, smiles_valid=True)
    outcome_no_coord, _, _, used_fallback_no_coord = (
        rdkit_validation._evaluate_roundtrip_candidate(
            ent_no_coord,
            "[Tc]1CCC(->1)",
            "test discrepancy",
            enable_chembl=False,
            chembl_severity_threshold=5,
            chembl_exempt_macrocycles=False,
            chembl_exempt_carbenes=False,
            allow_coordination_complexes=False,
            finding=None,
        )
    )
    assert outcome_no_coord == "invalid"
    assert used_fallback_no_coord is False
    assert not rdkit_validation._has_dative_ring_fallback_note(ent_no_coord)


def test_correction_rejected_dative_fallback_candidate_is_not_marked_or_indexed(
    no_opsin, monkeypatch
) -> None:
    old_smiles = "[Tc](=O)(=O)(=O)N1CCNCCNCC1.C(C)(C)(C)(C)(C)"
    candidate = "C12CCN(->1)CC(->2)"
    _, _, _, candidate_fb = rdkit_validation._validate_and_canonicalize_impl(
        candidate, allow_coordination_complexes=True
    )
    assert candidate_fb is True

    restored_indices: list[set[int]] = []
    original_restore = rdkit_validation._restore_dative_ring_fallback_marks

    def _spy_restore(entities, indices):
        restored_indices.append(set(indices))
        original_restore(entities, indices)

    monkeypatch.setattr(
        rdkit_validation, "_restore_dative_ring_fallback_marks", _spy_restore
    )
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles=candidate)],
    )
    profile = SimpleNamespace(
        allow_coordination_complexes=True,
        enable_rdkit=True,
        enable_ocsr=True,
    )
    updated, replacements = validate_and_correct_entities(
        entities=[ChemicalEntity(label="1", smiles=old_smiles)],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
        visual_domain_profile=profile,
    )
    ent = updated[0]
    assert ent.smiles == old_smiles
    assert "metal_loss" in (ent.oracle_notes or "")
    assert not rdkit_validation._has_dative_ring_fallback_note(ent)
    assert replacements == {}
    assert restored_indices
    assert all(0 not in indices for indices in restored_indices)


def test_vicor_rejected_prose_dative_fallback_candidate_is_not_marked(
    tmp_path, monkeypatch
) -> None:
    from PIL import Image

    crop = tmp_path / "complex.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    _, old_can, _, old_fb = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCNCC1", allow_coordination_complexes=True
    )
    candidate = "[Tc]12CCN(->1)CC(->2)"
    _, _, _, candidate_fb = rdkit_validation._validate_and_canonicalize_impl(
        candidate, allow_coordination_complexes=True
    )
    assert old_fb is False
    assert candidate_fb is True
    monkeypatch.setattr(
        rdkit_validation,
        "_candidate_violations",
        lambda *_args, **_kwargs: ["forced prose violation"],
    )
    ent = ChemicalEntity(label="1", smiles=old_can, smiles_valid=True)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                discrepancy="wrong structure",
                corrected_smiles=candidate,
            )
        ]
    )
    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="always",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        findings=[OracleFinding(label="1")],
    )
    assert ent.smiles == old_can
    assert ent.provenance_status == "mismatch_flagged"
    assert not rdkit_validation._has_dative_ring_fallback_note(ent)
    assert "visual_roundtrip_rejected_prose" in (ent.oracle_notes or "")


def test_apply_roundtrip_acceptance_clears_stale_marker_without_findings() -> None:
    _, old_can, _, old_fb = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCN(->1)", allow_coordination_complexes=True
    )
    _, new_can, _, new_fb = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCNCC1", allow_coordination_complexes=True
    )
    assert old_fb is True
    assert new_fb is False
    ent = ChemicalEntity(label="1", smiles=old_can, smiles_valid=True)
    rdkit_validation._mark_dative_ring_fallback(ent)
    ent.oracle_notes = f"kept note; {ent.oracle_notes}"

    rdkit_validation._apply_roundtrip_acceptance(
        ent,
        new_can,
        "fixed",
        {},
        idx=0,
        findings=None,
        note_prefix="visual_roundtrip_corrected",
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        used_dative_fallback=False,
    )
    assert ent.smiles == new_can
    assert not rdkit_validation._has_dative_ring_fallback_note(ent)
    assert "kept note" in (ent.oracle_notes or "")
    assert "visual_roundtrip_corrected" in (ent.oracle_notes or "")


def test_apply_roundtrip_acceptance_keeps_dative_marker_after_reverify(
    monkeypatch,
) -> None:
    _, old_can, _, old_fb = rdkit_validation._validate_and_canonicalize_impl(
        "[Tc]1CCNCC1", allow_coordination_complexes=True
    )
    candidate = "[Tc]12CCN(->1)CC(->2)"
    _, new_can, _, new_fb = rdkit_validation._validate_and_canonicalize_impl(
        candidate, allow_coordination_complexes=True
    )
    assert old_fb is False
    assert new_fb is True
    ent = ChemicalEntity(label="1", smiles=old_can, smiles_valid=True)

    def _fake_reverify(entity, finding, **_kwargs):
        entity.oracle_notes = None
        return finding

    monkeypatch.setattr(rdkit_validation, "_call_reverify_oracle", _fake_reverify)
    outcome, accepted_can, _note, used_fallback = (
        rdkit_validation._evaluate_roundtrip_candidate(
            ent,
            candidate,
            "dative correction",
            enable_chembl=False,
            chembl_severity_threshold=5,
            chembl_exempt_macrocycles=False,
            chembl_exempt_carbenes=False,
            allow_coordination_complexes=True,
            finding=None,
        )
    )
    assert outcome == "accepted"
    assert accepted_can == new_can
    assert used_fallback is True
    finding = OracleFinding(label="1")
    rdkit_validation._apply_roundtrip_acceptance(
        ent,
        new_can,
        "dative correction",
        {},
        idx=0,
        findings=[finding],
        note_prefix="visual_roundtrip_corrected",
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        used_dative_fallback=used_fallback,
    )
    assert rdkit_validation._has_dative_ring_fallback_note(ent)
    assert rdkit_validation._DATIVE_RING_FALLBACK_NOTE in (ent.oracle_notes or "")
    assert "visual_roundtrip_corrected" in (ent.oracle_notes or "")


def test_visual_roundtrip_syntax_retry_is_single_batched_call() -> None:
    entities = [
        ChemicalEntity(label="1", smiles="CCCO", smiles_valid=True),
        ChemicalEntity(label="2", smiles="CCCN", smiles_valid=True),
        ChemicalEntity(label="3", smiles="CCCC", smiles_valid=True),
    ]
    repair_candidates = [
        ("1", 0, entities[0], "bad one", None),
        ("2", 1, entities[1], "bad two", None),
        ("3", 2, entities[2], "bad three", None),
    ]
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label=lbl,
                    matches_drawing=False,
                    corrected_smiles="C1CC",
                )
                for lbl in ("1", "2", "3")
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(label="3", corrected_smiles="CCC"),
                SmilesCorrectionItem(label="decoy", corrected_smiles="CCCl"),
                SmilesCorrectionItem(label="1", corrected_smiles="CCO"),
                SmilesCorrectionItem(label="2", corrected_smiles="CCN"),
            ]
        ),
    ]
    replacements: dict[str, str] = {}
    rdkit_validation._run_visual_roundtrip_repair(
        repair_candidates,
        [],
        client,
        replacements,
        gen_kwargs={
            "response_schema": VisualRoundTripResponse,
            "stage_name": "visual_roundtrip_check",
            "media_resolution": "high",
            "max_output_tokens": 32768,
            "thinking_level": "medium",
        },
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        findings=None,
    )
    assert client.generate_structured.call_count == 2
    retry_call = client.generate_structured.call_args_list[1]
    assert retry_call.kwargs["stage_name"] == "visual_roundtrip_syntax_repair"
    assert "media_resolution" not in retry_call.kwargs
    assert retry_call.kwargs["max_output_tokens"] == 8192
    assert retry_call.kwargs["thinking_level"] == "low"
    system_instruction = retry_call.kwargs["system_instruction"]
    assert system_instruction == rdkit_validation._read_rdkit_coordination_fragment()
    assert "central metal atom" in system_instruction
    assert "dative" in system_instruction
    retry_prompt = retry_call.args[0][0]
    for lbl in ("1", "2", "3"):
        assert f"Label '{lbl}'" in retry_prompt
    assert [e.smiles for e in entities] == ["CCO", "CCN", "CCC"]
    assert replacements == {"CCCO": "CCO", "CCCN": "CCN", "CCCC": "CCC"}


def test_visual_roundtrip_syntax_retry_disabled_without_coordination() -> None:
    ent = ChemicalEntity(label="1", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="1",
                matches_drawing=False,
                corrected_smiles="C1CC",
            )
        ]
    )
    replacements: dict[str, str] = {}
    rdkit_validation._run_visual_roundtrip_repair(
        [("1", 0, ent, "bad", None)],
        [],
        client,
        replacements,
        gen_kwargs={
            "response_schema": VisualRoundTripResponse,
            "stage_name": "visual_roundtrip_check",
        },
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=False,
        findings=None,
    )
    assert client.generate_structured.call_count == 1
    assert replacements == {}
    assert ent.smiles == "CCCO"


def test_visual_roundtrip_syntax_retry_lowers_thinking_and_caps_tokens() -> None:
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")]
    )
    gen_kwargs = {
        "thinking_level": "medium",
        "max_output_tokens": 32768,
        "media_resolution": "high",
    }
    original_kwargs = dict(gen_kwargs)

    results = rdkit_validation._run_visual_roundtrip_syntax_retry(
        client,
        [("1", "1", "CCO", "bad valence")],
        gen_kwargs=gen_kwargs,
        allow_coordination_complexes=True,
    )

    assert results == ["CCO"]
    call_kwargs = client.generate_structured.call_args.kwargs
    assert call_kwargs["thinking_level"] == "low"
    assert call_kwargs["max_output_tokens"] == 8192
    assert "media_resolution" not in call_kwargs
    assert gen_kwargs == original_kwargs


def test_visual_roundtrip_syntax_retry_preserves_small_token_budget() -> None:
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")]
    )

    rdkit_validation._run_visual_roundtrip_syntax_retry(
        client,
        [("1", "1", "CCO", "bad valence")],
        gen_kwargs={"thinking_level": "medium", "max_output_tokens": 2048},
        allow_coordination_complexes=True,
    )

    call_kwargs = client.generate_structured.call_args.kwargs
    assert call_kwargs["thinking_level"] == "low"
    assert call_kwargs["max_output_tokens"] == 2048


def test_visual_roundtrip_syntax_retry_respects_explicit_thinking_budget() -> None:
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[SmilesCorrectionItem(label="1", corrected_smiles="CCO")]
    )

    rdkit_validation._run_visual_roundtrip_syntax_retry(
        client,
        [("1", "1", "CCO", "bad valence")],
        gen_kwargs={
            "thinking_level": "medium",
            "thinking_budget": 512,
            "max_output_tokens": 32768,
        },
        allow_coordination_complexes=True,
    )

    call_kwargs = client.generate_structured.call_args.kwargs
    assert call_kwargs["thinking_level"] == "medium"
    assert call_kwargs["thinking_budget"] == 512


def test_drops_metal_center_handles_unparseable_metal_smiles() -> None:
    assert rdkit_validation._drops_metal_center(
        "[Re](<-C#O)(<-C#O",
        "C#O",
        allow_coordination_complexes=True,
    ) is True


def test_drops_metal_center_handles_isotope_prefixed_unparseable_metal_smiles() -> None:
    assert rdkit_validation._drops_metal_center(
        "[188Re](<-P",
        "CP(C)C",
        allow_coordination_complexes=True,
    ) is True


def test_drops_metal_center_ignores_nonmetal_bracket_tokens() -> None:
    assert rdkit_validation._drops_metal_center(
        "[NH4+](C",
        "C",
        allow_coordination_complexes=True,
    ) is False


def test_drops_metal_center_rejects_dummy_atom_candidate() -> None:
    assert rdkit_validation._drops_metal_center(
        "[Re](<-C#O",
        "[*:1]",
        allow_coordination_complexes=True,
    ) is False


def test_drops_metal_center_inactive_without_coordination_flag() -> None:
    assert rdkit_validation._drops_metal_center(
        "[Re](<-C#O",
        "C#O",
        allow_coordination_complexes=False,
    ) is False


@pytest.mark.parametrize(
    ("old_smiles", "new_can"),
    [
        ("[99mTc](=O)(S)S", "CC(=O)S"),
        ("[188Re]Cl", "CCl"),
        ("[195mPtCl4]", "CCCC"),
    ],
)
def test_drops_metal_center_detects_metastable_isotope_metal(
    old_smiles: str,
    new_can: str,
) -> None:
    assert rdkit_validation._drops_metal_center(
        old_smiles,
        new_can,
        allow_coordination_complexes=True,
    ) is True


def test_drops_metal_center_ignores_nonmetal_fragments() -> None:
    assert rdkit_validation._drops_metal_center(
        "[NH4+].[CH3-]",
        "CN",
        allow_coordination_complexes=True,
    ) is False


@pytest.mark.parametrize("smiles", ["[*:1]", "[13C]"])
def test_smiles_text_has_metal_ignores_nonmetal_bracket_tokens(smiles: str) -> None:
    assert rdkit_validation._smiles_text_has_metal(smiles) is False


def test_drops_metal_center_ignores_isotope_dummy_atom_candidate() -> None:
    assert rdkit_validation._drops_metal_center(
        "[99mTc](=O)S",
        "[1*]S",
        allow_coordination_complexes=True,
    ) is False


def test_visual_roundtrip_empty_label_matches_check(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "empty_label.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    ent = ChemicalEntity(label="", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(
        items=[
            VisualRoundTripItem(
                label="[#1]",
                matches_drawing=False,
                discrepancy="wrong chain length",
                corrected_smiles="CCO",
            )
        ]
    )

    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="always",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=False,
    )

    assert ent.label == ""
    assert ent.smiles == "CCO"
    prompt = client.generate_structured.call_args.args[0][-1]
    assert "- Label '[#1]':" in prompt


def test_visual_roundtrip_empty_label_matches_repair(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "empty_label_repair.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    ent = ChemicalEntity(label="", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="[#1]",
                    matches_drawing=False,
                    discrepancy="wrong chain length",
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="[#1]",
                    matches_drawing=False,
                    corrected_smiles="CCO",
                )
            ]
        ),
    ]

    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="always",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=False,
    )

    assert ent.label == ""
    assert ent.smiles == "CCO"
    assert [
        call.kwargs.get("stage_name")
        for call in client.generate_structured.call_args_list
    ] == ["visual_roundtrip_check", "visual_roundtrip_repair"]
    repair_prompt = client.generate_structured.call_args_list[1].args[0][-1]
    assert "- Label '[#1]':" in repair_prompt


def test_visual_roundtrip_empty_label_matches_syntax_retry(tmp_path) -> None:
    from PIL import Image

    crop = tmp_path / "empty_label_retry.png"
    Image.new("RGB", (32, 32), color="white").save(crop)
    ent = ChemicalEntity(label="", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.side_effect = [
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="[#1]",
                    matches_drawing=False,
                    discrepancy="wrong chain length",
                )
            ]
        ),
        VisualRoundTripResponse(
            items=[
                VisualRoundTripItem(
                    label="[#1]",
                    matches_drawing=False,
                    corrected_smiles="C1CC",
                )
            ]
        ),
        SmilesCorrectionResponse(
            corrections=[
                SmilesCorrectionItem(label="[#1]", corrected_smiles="CCO"),
            ]
        ),
    ]

    rdkit_validation._run_visual_roundtrip_check(
        [ent],
        [crop],
        client,
        {},
        mode="always",
        min_chain_carbons=6,
        min_heavy_atoms=35,
        resolved_model=None,
        resolved_temp=None,
        resolved_tokens=None,
        resolved_res=None,
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
    )

    assert ent.label == ""
    assert ent.smiles == "CCO"
    assert [
        call.kwargs.get("stage_name")
        for call in client.generate_structured.call_args_list
    ] == [
        "visual_roundtrip_check",
        "visual_roundtrip_repair",
        "visual_roundtrip_syntax_repair",
    ]
    retry_prompt = client.generate_structured.call_args_list[2].args[0][-1]
    assert "- Label '[#1]':" in retry_prompt


def test_visual_roundtrip_repair_prompt_excludes_coordination_when_disabled() -> None:
    ent = ChemicalEntity(label="cmpd-1", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(items=[])

    rdkit_validation._run_visual_roundtrip_repair(
        [("cmpd-1", 0, ent, "chain length mismatch", object())],
        [],
        client,
        {},
        gen_kwargs={},
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=False,
        findings=None,
    )

    prompt = client.generate_structured.call_args.args[0][-1]
    assert "coordination" not in prompt
    assert "metal" not in prompt
    assert "coordination sphere" not in prompt
    assert "explicit NH/OH hydrogens on donor atoms) that genuinely contradict" in prompt


def test_visual_roundtrip_repair_prompt_includes_coordination_when_enabled() -> None:
    ent = ChemicalEntity(label="cmpd-1", smiles="CCCO", smiles_valid=True)
    client = MagicMock()
    client.generate_structured.return_value = VisualRoundTripResponse(items=[])

    rdkit_validation._run_visual_roundtrip_repair(
        [("cmpd-1", 0, ent, "chain length mismatch", object())],
        [],
        client,
        {},
        gen_kwargs={},
        enable_chembl=False,
        chembl_severity_threshold=5,
        chembl_exempt_macrocycles=False,
        chembl_exempt_carbenes=False,
        allow_coordination_complexes=True,
        findings=None,
    )

    prompt = client.generate_structured.call_args.args[0][-1]
    assert ", coordination bonds to the metal" in prompt
    assert "MUST keep the metal atom and its coordination sphere" in prompt


def test_rdkit_correction_empty_label_uses_bracket_prompt_and_matches() -> None:
    client = MagicMock()
    client.generate_structured.return_value = SmilesCorrectionResponse(
        corrections=[
            SmilesCorrectionItem(label="[#1]", corrected_smiles="CCO"),
        ]
    )
    ent = ChemicalEntity(
        label="",
        smiles="INVALID_SMILES_123",
        role="starting_material",
    )

    updated, _replacements = validate_and_correct_entities(
        entities=[ent],
        crop_paths=[],
        client=client,
        config=_default_config(),
        max_attempts=1,
        context="",
    )

    assert updated[0].label == ""
    assert updated[0].smiles == "CCO"
    prompt = client.generate_structured.call_args.args[0][-1]
    assert "- Label '[#1]':" in prompt

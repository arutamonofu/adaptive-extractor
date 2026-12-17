"""Smoke checks for the production config/ (no hashes, no dataset names)."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
import yaml

from ae.core.config import Settings
from ae.core.schema import load_schema_from_yaml
from ae.core.schema.tools import normalize_tool_spec

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


@pytest.mark.unit
def test_production_schema_is_valid_and_consistent():
    cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
    assert cfg.fields
    assert cfg.compare_fields
    assert set(cfg.compare_fields) <= set(cfg.fields)
    for spec in cfg.tools:
        assert normalize_tool_spec(spec).name


@pytest.mark.unit
def test_production_instruction_is_parseable():
    data = tomllib.loads((CONFIG_DIR / "baseline_instruction.txt").read_text(encoding="utf-8"))
    for key in ("description", "instructions", "prompt"):
        assert data.get(key, "").strip()


@pytest.mark.unit
def test_production_core_paths_use_single_dataset():
    paths = yaml.safe_load((CONFIG_DIR / "core.yaml").read_text(encoding="utf-8"))["paths"]
    ds = paths["dataset"]
    for key in (
        "pdf_dir",
        "ground_truth_file",
        "splits_file",
        "ingestion_dir",
        "generated_prompt_file",
        "generated_schema_file",
        "agents_dir",
        "extracted_dir",
    ):
        assert ds in Path(paths[key]).parts, f"{key} does not point to dataset {ds!r}"


@pytest.mark.unit
def test_production_semantic_optimization_paths_use_active_dataset():
    active_ds = yaml.safe_load((CONFIG_DIR / "core.yaml").read_text(encoding="utf-8"))["paths"][
        "dataset"
    ]
    sem_opt = yaml.safe_load(
        (CONFIG_DIR / "semantic_optimization.yaml").read_text(encoding="utf-8")
    )["semantic_optimization"]["execution"]
    for key in ("artifacts_dir", "corrected_gt_file"):
        assert active_ds in Path(sem_opt[key]).parts, (
            f"semantic_optimization.execution.{key} does not point to active dataset {active_ds!r}"
        )


@pytest.mark.unit
def test_production_settings_load(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-offline-key")
    settings = Settings.load(config_path=CONFIG_DIR, load_env_file=False)
    assert settings.paths.dataset
    assert settings.ingestion.stages.parse_visuals.molecule.validation
    assert settings.extraction.repair_llm
    assert settings.semantic_optimization.tier_4a_model


@pytest.mark.unit
def test_production_metal_choices_optional_literal():
    from pydantic import ValidationError

    from ae.core.schema import create_all_models

    cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
    assert cfg.visual_domain_profile == "coordination_complexes"
    assert cfg.fields["metal"].choices == ["Ga", "Gd", "Tc", "Lu"]

    record_model, _ = create_all_models(cfg)
    assert record_model(metal=None).metal is None
    assert record_model(metal="Ga").metal == "Ga"
    with pytest.raises(ValidationError):
        record_model(metal="Re")


@pytest.mark.unit
def test_production_schema_demetallates_without_react_tool_and_has_prompt_hints():
    cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
    tool_names = [normalize_tool_spec(t).name for t in cfg.tools]
    assert tool_names == ["assemble_markush_smiles", "resolve_iupac_to_smiles"]

    params = cfg.fields["SMILES"].validators[0].params
    assert params["isomeric"] is False
    assert params["demetallate_environment"] is True
    assert params["smiles_type_field"] == "SMILES_type"
    assert params["metal_field"] is None

    smiles_desc = cfg.fields["SMILES"].description
    assert "Chemical Entities Registry" in smiles_desc
    assert 'SMILES_type = "environment"' in smiles_desc
    assert 'SMILES_type = "ligand"' in smiles_desc
    assert "metal-free ligand SMILES" in smiles_desc

    compound_desc = cfg.fields["compound_name"].description
    assert "compound_name: null" in compound_desc
    assert "panel labels" in compound_desc
    for article_literal in ("3C", "6A", "9A"):
        assert article_literal not in compound_desc

    metal_desc = cfg.fields["metal"].description
    assert "M = ..." in metal_desc
    assert 'SMILES_type = "ligand"' in metal_desc
    assert "[*:1]" in metal_desc
    for allowed_metal in ("Ga", "Gd", "Tc", "Lu"):
        assert allowed_metal in metal_desc
    assert "M = Re, Tc" not in metal_desc
    assert 'metal: "Tc"' not in metal_desc
    import re

    assert re.search(r"\bRe\b", metal_desc) is None

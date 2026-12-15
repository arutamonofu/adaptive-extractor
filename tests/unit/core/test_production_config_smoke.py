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
def test_production_settings_load(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-offline-key")
    settings = Settings.load(config_path=CONFIG_DIR, load_env_file=False)
    assert settings.paths.dataset

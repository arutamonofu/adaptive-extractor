"""Tier 1 offline E2E tests for Core Config, Schema, Quantities, and Chemistry.

Covers Features F5, F6 (SchemaConfig), F9, F10, F11, F12, F13, F14, and F15
with >= 5 distinct requirement-driven test cases per feature (>= 45 cases total).
All tests run 100% offline with zero paid LLM/VLM/API calls.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest
import yaml

from ae.core.cli import add_dataset_arguments, run_cli_use_case
from ae.core.config.optimization_settings import MoleculeValidationConfig
from ae.core.config.paths_settings import PathsConfig
from ae.core.config.settings import Settings
from ae.core.schema.config import (
    ExtractionBundle,
    FieldSpec,
    SchemaConfig,
    VisualDomainProfileConfig,
)
from ae.core.schema.domain_tools.chemistry import resolve_iupac_batch
from ae.core.schema.domain_tools.opsin_runner import (
    ensure_java_in_path,
    invoke_py2opsin_with_timeout,
    resolve_names_via_py2opsin,
)
from ae.core.schema.dynamic_models import create_all_models, create_row_converter
from ae.core.schema.loader import (
    load_schema_complete,
    load_schema_from_yaml,
    save_schema_to_yaml,
)
from ae.core.schema.quantity_validators import (
    compare_numeric_quantity_values,
    compare_unit_values,
    parse_numeric_quantity,
    validate_numeric_quantity,
    validate_unit,
)
from ae.core.schema.validators import FieldValidatorSpec, validate_field_value
from ae.extraction.sanity import (
    SanityCheckConfig,
    StructuredOutputSanityError,
    validate_structured_output_sanity,
)
from tests.unit.e2e_offline.conftest import (
    REPO_ROOT,
    build_isolated_config_dir,
    build_synthetic_dataset,
    install_fake_py2opsin,
    make_wide_schema_fields,
    render_schema_yaml,
)

# ============================================================================
# F5: PathsConfig --dataset / dataset_root Resolver (6 cases)
# ============================================================================


def test_f5_paths_config_resolve_dataset_default_root(tmp_path: Path) -> None:
    ds_info = build_synthetic_dataset(tmp_path, dataset_name="alpha_ds", num_docs=4)
    base_paths = PathsConfig(
        config_dir=tmp_path / "config",
        schema_file=tmp_path / "config" / "schema.yaml",
        baseline_prompt_file=tmp_path / "config" / "baseline_instruction.txt",
        pdf_dir=tmp_path / "data" / "raw" / "pdf",
        ground_truth_file=tmp_path / "data" / "raw" / "ground_truth.csv",
        splits_file=tmp_path / "data" / "raw" / "splits.json",
        ingestion_dir=tmp_path / "data" / "interim" / "ingestion",
        generated_prompt_file=(
            tmp_path / "data" / "interim" / "semantic_optimization" / "generated_instruction.txt"
        ),
        generated_schema_file=(
            tmp_path / "data" / "interim" / "semantic_optimization" / "generated_schema.yaml"
        ),
        agents_dir=tmp_path / "data" / "processed" / "agents",
        extracted_dir=tmp_path / "data" / "processed" / "extracted",
    )

    resolved = base_paths.resolve_dataset(dataset="alpha_ds", base_dir=tmp_path)
    assert resolved.dataset == "alpha_ds"
    assert resolved.pdf_dir == ds_info["pdf_dir"]
    assert resolved.ground_truth_file == ds_info["gt_path"]
    assert resolved.splits_file == ds_info["splits_path"]
    assert resolved.schema_file == ds_info["schema_path"]
    assert resolved.baseline_prompt_file == ds_info["baseline_path"]
    assert resolved.ingestion_dir == tmp_path / "data" / "interim" / "alpha_ds" / "ingestion"
    sem_dir = tmp_path / "data" / "interim" / "alpha_ds" / "semantic_optimization"
    assert resolved.generated_prompt_file == sem_dir / "generated_instruction.txt"
    assert resolved.generated_schema_file == sem_dir / "generated_schema.yaml"
    assert resolved.agents_dir == tmp_path / "data" / "processed" / "alpha_ds" / "agents"
    assert resolved.extracted_dir == tmp_path / "data" / "processed" / "alpha_ds" / "extracted"


def test_f5_settings_apply_dataset_syncs_ingestion_and_semopt(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    build_synthetic_dataset(tmp_path, dataset_name="beta_ds", num_docs=4)

    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    settings.apply_dataset(dataset="beta_ds")

    expected_ing = tmp_path / "data" / "interim" / "beta_ds" / "ingestion"
    expected_sem = tmp_path / "data" / "interim" / "beta_ds" / "semantic_optimization"
    assert settings.paths.dataset == "beta_ds"
    assert settings.ingestion.ingestion_dir == expected_ing
    assert settings.semantic_optimization.execution.artifacts_dir == expected_sem
    assert (
        settings.semantic_optimization.execution.corrected_gt_file
        == expected_sem / "ground_truth_corrected.csv"
    )


def test_f5_dataset_none_preserves_core_yaml_backward_compatibility(
    monkeypatch: pytest.MonkeyPatch,
    frozen_config_dir: Path,
    frozen_dataset_name: str,
) -> None:
    """Default Settings.load() without --dataset resolves core.yaml dataset contract."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    root = frozen_config_dir.parent
    settings = Settings.load(config_path=frozen_config_dir, load_env_file=False)

    assert settings.paths.dataset == frozen_dataset_name
    assert settings.paths.dataset_root is None
    assert settings.paths.pdf_dir == (
        root / "data" / "datasets" / frozen_dataset_name / "pdf"
    )
    assert settings.paths.ingestion_dir == (
        root / "data" / "interim" / frozen_dataset_name / "ingestion"
    )
    assert settings.paths.agents_dir == (
        root / "data" / "processed" / frozen_dataset_name / "agents"
    )
    assert settings.paths.extracted_dir == (
        root / "data" / "processed" / frozen_dataset_name / "extracted"
    )
    assert settings.paths.schema_file.parts[-2:] == ("config", "schema.yaml")
    assert settings.paths.ground_truth_file == (
        root
        / "data"
        / "datasets"
        / frozen_dataset_name
        / "ground_truth"
        / "ground_truth.csv"
    )
    assert settings.paths.splits_file == (
        root
        / "data"
        / "datasets"
        / frozen_dataset_name
        / "sampling"
        / "splits.json"
    )

    unchanged = settings.paths.resolve_dataset(dataset=None, dataset_root=None)
    assert unchanged.pdf_dir.parts[-3:] == settings.paths.pdf_dir.parts[-3:]
    assert unchanged.ingestion_dir.parts[-3:] == settings.paths.ingestion_dir.parts[-3:]
    assert unchanged.agents_dir.parts[-3:] == settings.paths.agents_dir.parts[-3:]


def test_f5_dataset_layout_variants_and_optional_schema_baseline(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)

    # Variant A: pdf/, ground_truth/custom_gt.csv, sampling/splits.json + optional overrides
    ds_a = tmp_path / "data" / "datasets" / "layout_a"
    (ds_a / "pdf").mkdir(parents=True)
    (ds_a / "ground_truth").mkdir(parents=True)
    (ds_a / "sampling").mkdir(parents=True)
    (ds_a / "ground_truth" / "custom_gt.csv").write_text("pdf,record_id\nd1.pdf,1\n")
    (ds_a / "sampling" / "splits.json").write_text('{"train":["d1"],"val":[],"test":[]}')
    (ds_a / "schema.yaml").write_text(
        "name: custom_a\nfields:\n  record_id:\n    type: str\n"
        "compare_fields:\n  - record_id\nfloat_tolerance: 0.05\n",
        encoding="utf-8",
    )
    (ds_a / "baseline_instruction.txt").write_text("Custom baseline A", encoding="utf-8")

    s_a = Settings.load(config_path=cfg_dir, load_env_file=False, dataset="layout_a")
    assert s_a.paths.pdf_dir == ds_a / "pdf"
    assert s_a.paths.ground_truth_file == ds_a / "ground_truth" / "custom_gt.csv"
    assert s_a.paths.splits_file == ds_a / "sampling" / "splits.json"
    assert s_a.paths.schema_file == ds_a / "schema.yaml"
    assert s_a.paths.baseline_prompt_file == ds_a / "baseline_instruction.txt"

    # Variant B: pdfs/, root ground_truth.csv, root splits.json, without optional schema/baseline
    ds_b = tmp_path / "data" / "datasets" / "layout_b"
    (ds_b / "pdfs").mkdir(parents=True)
    (ds_b / "ground_truth.csv").write_text("pdf,record_id\nd1.pdf,1\n", encoding="utf-8")
    (ds_b / "splits.json").write_text('{"train":["d1"],"val":[],"test":[]}', encoding="utf-8")

    s_b = Settings.load(config_path=cfg_dir, load_env_file=False, dataset="layout_b")
    assert s_b.paths.pdf_dir == ds_b / "pdfs"
    assert s_b.paths.ground_truth_file == ds_b / "ground_truth.csv"
    assert s_b.paths.splits_file == ds_b / "splits.json"
    assert s_b.paths.schema_file == cfg_dir / "schema.yaml"
    assert s_b.paths.baseline_prompt_file == cfg_dir / "baseline_instruction.txt"


def test_f5_dataset_root_infers_name_and_zero_repo_dataset_configs(tmp_path: Path) -> None:
    cfg_dir = build_isolated_config_dir(tmp_path)
    custom_root = tmp_path / "external_corpora" / "custom_corpus_x"
    (custom_root / "pdfs").mkdir(parents=True)
    (custom_root / "ground_truth.csv").write_text("pdf,record_id\nd1.pdf,R1\n", encoding="utf-8")
    (custom_root / "splits.json").write_text('{"train":["d1"],"val":[],"test":[]}')

    settings = Settings.load(
        config_path=cfg_dir,
        load_env_file=False,
        dataset_root=custom_root,
    )
    assert settings.paths.dataset == "custom_corpus_x"
    assert settings.paths.dataset_root == custom_root
    assert settings.paths.pdf_dir == custom_root / "pdfs"
    assert settings.paths.ingestion_dir == (
        tmp_path / "data" / "interim" / "custom_corpus_x" / "ingestion"
    )
    assert settings.paths.extracted_dir == (
        tmp_path / "data" / "processed" / "custom_corpus_x" / "extracted"
    )

    repo_yaml_files = sorted(p.name for p in (REPO_ROOT / "config").glob("*.yaml"))
    assert repo_yaml_files == [
        "core.yaml",
        "extraction.yaml",
        "ingestion.yaml",
        "schema.yaml",
        "semantic_optimization.yaml",
        "syntactic_optimization.yaml",
    ]


def test_f5_run_cli_use_case_forwards_dataset_and_dataset_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    cfg_dir = build_isolated_config_dir(tmp_path)
    ds_root = tmp_path / "external_ds" / "cli_ds"
    (ds_root / "pdf").mkdir(parents=True)
    (ds_root / "ground_truth.csv").write_text("pdf,record_id\nd1.pdf,R1\n", encoding="utf-8")

    parser = argparse.ArgumentParser(prog="test-cli")
    parser.add_argument("--config", type=str, required=True)
    add_dataset_arguments(parser)

    captured: Dict[str, Any] = {}

    def _build_req(_args: Any, settings: Settings, _cancel: threading.Event) -> Settings:
        captured["settings"] = settings
        return settings

    rc = run_cli_use_case(
        [
            "--config",
            str(cfg_dir),
            "--dataset",
            "cli_ds_alias",
            "--dataset-root",
            str(ds_root),
        ],
        parser,
        _build_req,
        lambda s: s,
        lambda _s: 0,
    )
    assert rc == 0
    resolved = captured["settings"]
    assert resolved.paths.dataset == "cli_ds_alias"
    assert resolved.paths.dataset_root == ds_root
    assert resolved.paths.pdf_dir == ds_root / "pdf"
    assert resolved.ingestion.ingestion_dir == (
        tmp_path / "data" / "interim" / "cli_ds_alias" / "ingestion"
    )


# ============================================================================
# F6: SchemaConfig.visual_domain_profile (5 cases)
# ============================================================================


@pytest.mark.parametrize(
    ("preset", "expected_flags"),
    [
        (
            "generic",
            {
                "enable_ocsr": False,
                "enable_rdkit": False,
                "enable_markush": False,
                "enable_chemistry_callouts": False,
                "keep_microscopy": False,
                "default_visual_type": "mixed",
                "allow_coordination_complexes": False,
            },
        ),
        (
            "organic_molecules",
            {
                "enable_ocsr": True,
                "enable_rdkit": True,
                "enable_markush": True,
                "enable_chemistry_callouts": True,
                "keep_microscopy": False,
                "default_visual_type": "molecule",
                "allow_coordination_complexes": False,
            },
        ),
        (
            "coordination_complexes",
            {
                "enable_ocsr": True,
                "enable_rdkit": True,
                "enable_markush": True,
                "enable_chemistry_callouts": True,
                "keep_microscopy": False,
                "default_visual_type": "molecule",
                "allow_coordination_complexes": True,
            },
        ),
        (
            "nanomaterials",
            {
                "enable_ocsr": False,
                "enable_rdkit": False,
                "enable_markush": False,
                "enable_chemistry_callouts": False,
                "keep_microscopy": True,
                "default_visual_type": "mixed",
                "allow_coordination_complexes": False,
            },
        ),
        (
            "multicomponent",
            {
                "enable_ocsr": True,
                "enable_rdkit": True,
                "enable_markush": True,
                "enable_chemistry_callouts": True,
                "keep_microscopy": True,
                "default_visual_type": "mixed",
                "allow_coordination_complexes": True,
            },
        ),
    ],
)
def test_f6_visual_domain_profile_presets_resolve_expected_flags(
    preset: str, expected_flags: Dict[str, Any]
) -> None:
    schema = SchemaConfig(
        name=f"schema_{preset}",
        fields={"record_id": FieldSpec(type=str)},
        compare_fields=["record_id"],
        visual_domain_profile=preset,
    )
    resolved = schema.get_visual_domain_profile()
    assert isinstance(resolved, VisualDomainProfileConfig)
    assert resolved.name == preset
    for attr, expected in expected_flags.items():
        assert getattr(resolved, attr) == expected


def test_f6_visual_domain_profile_structured_config_flags() -> None:
    profile = VisualDomainProfileConfig(
        name="custom_bio",
        enable_ocsr=True,
        enable_rdkit=False,
        enable_markush=False,
        enable_chemistry_callouts=True,
        keep_microscopy=True,
        default_visual_type="chart",
        allow_coordination_complexes=False,
    )
    schema = SchemaConfig(
        name="bio_assay",
        fields={"sample_id": FieldSpec(type=str), "signal": FieldSpec(type=float)},
        compare_fields=["sample_id", "signal"],
        visual_domain_profile=profile,
    )
    resolved = schema.get_visual_domain_profile()
    assert resolved is not None
    assert resolved.name == "custom_bio"
    assert resolved.enable_ocsr is True
    assert resolved.enable_rdkit is False
    assert resolved.enable_markush is False
    assert resolved.enable_chemistry_callouts is True
    assert resolved.keep_microscopy is True
    assert resolved.default_visual_type == "chart"
    assert resolved.allow_coordination_complexes is False


def test_f6_visual_domain_profile_dict_merges_preset_overrides() -> None:
    schema = SchemaConfig(
        name="nano_with_callouts",
        fields={"sample_id": FieldSpec(type=str)},
        compare_fields=["sample_id"],
        visual_domain_profile={
            "name": "nanomaterials",
            "enable_chemistry_callouts": True,
            "default_visual_type": "table",
        },
    )
    resolved = schema.get_visual_domain_profile()
    assert resolved is not None
    assert resolved.name == "nanomaterials"
    assert resolved.keep_microscopy is True
    assert resolved.enable_ocsr is False
    assert resolved.enable_chemistry_callouts is True
    assert resolved.default_visual_type == "table"


def test_f6_visual_domain_profile_yaml_round_trip(tmp_path: Path) -> None:
    preset_schema = SchemaConfig(
        name="coord_rt",
        fields={"complex_id": FieldSpec(type=str)},
        compare_fields=["complex_id"],
        visual_domain_profile="coordination_complexes",
    )
    preset_path = tmp_path / "preset_schema.yaml"
    save_schema_to_yaml(preset_schema, preset_path)
    reloaded_preset = load_schema_from_yaml(preset_path)
    assert reloaded_preset.visual_domain_profile == "coordination_complexes"
    resolved_preset = reloaded_preset.get_visual_domain_profile()
    assert resolved_preset is not None
    assert resolved_preset.allow_coordination_complexes is True

    custom_profile = VisualDomainProfileConfig(
        name="custom_nano",
        enable_ocsr=False,
        enable_rdkit=False,
        enable_markush=False,
        enable_chemistry_callouts=True,
        keep_microscopy=True,
        default_visual_type="mixed",
        allow_coordination_complexes=False,
    )
    struct_schema = SchemaConfig(
        name="struct_rt",
        fields={"sample_id": FieldSpec(type=str)},
        compare_fields=["sample_id"],
        visual_domain_profile=custom_profile,
    )
    struct_path = tmp_path / "struct_schema.yaml"
    save_schema_to_yaml(struct_schema, struct_path)
    reloaded_struct = load_schema_from_yaml(struct_path)
    resolved_struct = reloaded_struct.get_visual_domain_profile()
    assert resolved_struct == custom_profile


def test_f6_visual_domain_profile_none_preserves_backward_compatibility(
    tmp_path: Path, frozen_schema_path: Path
) -> None:
    repo_schema = load_schema_from_yaml(frozen_schema_path)
    assert repo_schema.visual_domain_profile is None
    assert repo_schema.get_visual_domain_profile() is None
    assert repo_schema.get_schema_hash() == "671c8a3bda5c"

    saved_path = tmp_path / "roundtrip_none.yaml"
    save_schema_to_yaml(repo_schema, saved_path)
    raw_yaml = yaml.safe_load(saved_path.read_text(encoding="utf-8"))
    assert "visual_domain_profile" not in raw_yaml
    assert load_schema_from_yaml(saved_path).get_schema_hash() == "671c8a3bda5c"


# ============================================================================
# F9: Unified py2opsin Runner & ocsr_oracle Delegation (5 cases)
# ============================================================================


def test_f9_ensure_java_in_path_discovers_portable_jre(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    java_bin = fake_home / ".local" / "opt" / "temurin-jre" / "bin" / "java"
    java_bin.parent.mkdir(parents=True)
    java_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    java_bin.chmod(0o755)

    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    seen_which_paths: List[str] = []

    def _fake_which(cmd: str) -> str | None:
        if cmd != "java":
            return None
        env_path = os.environ.get("PATH", "")
        seen_which_paths.append(env_path)
        for segment in env_path.split(os.pathsep):
            cand = Path(segment) / "java"
            if cand.is_file():
                return str(cand)
        return None

    discovered = ensure_java_in_path(which_fn=_fake_which, home_fn=lambda: fake_home)
    assert discovered == str(java_bin)
    assert len(seen_which_paths) == 2


def test_f9_shared_runner_bounded_lru_cache_hits_and_evicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ctrl = install_fake_py2opsin(
        monkeypatch,
        {
            "benzene": "c1ccccc1",
            "toluene": "Cc1ccccc1",
            "phenol": "Oc1ccccc1",
        },
    )
    cache: OrderedDict[str, str] = OrderedDict()
    neg_cache: OrderedDict[str, str] = OrderedDict()
    lock = threading.Lock()

    out1 = resolve_names_via_py2opsin(
        [("benzene", "benzene"), ("toluene", "toluene")],
        cache=cache,
        cache_lock=lock,
        max_cache_size=2,
        negative_cache=neg_cache,
        ensure_java_fn=lambda: "/fake/java",
    )
    assert out1.fresh_results == {"benzene": "c1ccccc1", "toluene": "Cc1ccccc1"}
    assert len(ctrl.calls) == 1

    # Hit benzene so toluene becomes LRU, then insert phenol -> toluene evicted
    out2 = resolve_names_via_py2opsin(
        [("benzene", "benzene")],
        cache=cache,
        cache_lock=lock,
        max_cache_size=2,
        negative_cache=neg_cache,
        ensure_java_fn=lambda: "/fake/java",
    )
    assert out2.cached_hits == {"benzene": "c1ccccc1"}
    assert len(ctrl.calls) == 1

    out3 = resolve_names_via_py2opsin(
        [("phenol", "phenol")],
        cache=cache,
        cache_lock=lock,
        max_cache_size=2,
        negative_cache=neg_cache,
        ensure_java_fn=lambda: "/fake/java",
    )
    assert out3.fresh_results == {"phenol": "Oc1ccccc1"}
    assert list(cache.keys()) == ["benzene", "phenol"]


def test_f9_shared_runner_concurrency_semaphore_bounds_parallelism(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active_lock = threading.Lock()
    state = {"active": 0, "max_active": 0}

    def _slow_mapping(name: str) -> str:
        with active_lock:
            state["active"] += 1
            state["max_active"] = max(state["max_active"], state["active"])
        time.sleep(0.05)
        with active_lock:
            state["active"] -= 1
        return f"C({name})"

    install_fake_py2opsin(monkeypatch, _slow_mapping)
    cache: OrderedDict[str, str] = OrderedDict()
    cache_lock = threading.Lock()
    sem = threading.Semaphore(2)

    def _call(idx: int) -> Any:
        return resolve_names_via_py2opsin(
            [(f"mol_{idx}", f"mol_{idx}")],
            cache=cache,
            cache_lock=cache_lock,
            max_cache_size=16,
            semaphore=sem,
            ensure_java_fn=lambda: "/fake/java",
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, range(4)))

    assert all(r.fresh_results for r in results)
    assert state["max_active"] <= 2


def test_f9_timeout_worker_finally_cleans_tmp_fpath_without_race(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctrl = install_fake_py2opsin(monkeypatch, {"benzene": "c1ccccc1"}, delay_s=0.18)

    # 1. Direct shared invoke_py2opsin_with_timeout keeps tmp_fpath alive while worker runs
    tmp_file = tmp_path / "shared_opsin.txt"
    tmp_file.write_text("", encoding="utf-8")

    def _py2opsin_from_sys(names: List[str], **kw: Any) -> Any:
        import sys

        return sys.modules["py2opsin"].py2opsin(names, **kw)

    with pytest.raises(TimeoutError):
        invoke_py2opsin_with_timeout(
            _py2opsin_from_sys,
            ["benzene"],
            tmp_fpath=str(tmp_file),
            timeout_s=0.02,
        )
    # Must still exist while daemon worker is sleeping, then be cleaned by worker finally
    assert tmp_file.exists()
    time.sleep(0.25)
    assert not tmp_file.exists()

    # 2. Public resolve_iupac_batch returns clean error and worker cleans tmp_fpath
    res = resolve_iupac_batch(iupac_names=["benzene"], timeout_s=0.02)
    assert res["resolved"] == []
    assert res["errors"]
    assert "timed out" in res["errors"][0]["error"].lower()
    time.sleep(0.25)
    assert ctrl.tmp_paths_seen
    assert all(not Path(p).exists() for p in ctrl.tmp_paths_seen)


def test_f9_ocsr_oracle_delegation_preserves_cache_and_which_hooks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ae.ingestion.parsers.gemini.stages import ocsr_oracle

    ctrl = install_fake_py2opsin(
        monkeypatch,
        {"ethanol": "CCO", "benzene": "c1ccccc1"},
    )
    resolved = ocsr_oracle._resolve_iupac_via_opsin(["ethanol", "benzene"])
    assert resolved == {"ethanol": "CCO", "benzene": "c1ccccc1"}
    assert len(ctrl.calls) == 1
    assert ("ethanol", False) in ocsr_oracle._OPSIN_CACHE

    # Second lookup served from ocsr_oracle._OPSIN_CACHE without invoking py2opsin again
    resolved_cached = ocsr_oracle._resolve_iupac_via_opsin(["ethanol"])
    assert resolved_cached == {"ethanol": "CCO"}
    assert len(ctrl.calls) == 1

    # Module-level shutil.which hook on ocsr_oracle controls Java discovery
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))
    monkeypatch.setattr(ocsr_oracle.shutil, "which", lambda _cmd: None)
    unmapped = ocsr_oracle._resolve_iupac_via_opsin(["propane"])
    assert unmapped == {"propane": None}
    assert len(ctrl.calls) == 1


# ============================================================================
# F10: Configurable ChEMBL Checks & Severity (5 cases)
# ============================================================================


def test_f10_molecule_validation_config_defaults_and_repo_ingestion_yaml(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    default_cfg = MoleculeValidationConfig()
    assert default_cfg.enable_chembl_checks is True
    assert default_cfg.chembl_severity_threshold == 5
    assert default_cfg.chembl_exempt_macrocycles is False
    assert default_cfg.chembl_exempt_carbenes is False

    repo_settings = Settings.load(config_path=REPO_ROOT / "config", load_env_file=False)
    repo_mol_cfg = repo_settings.ingestion.stages.parse_visuals.molecule.validation
    assert repo_mol_cfg.enable_chembl_checks is True
    assert repo_mol_cfg.chembl_severity_threshold == 5
    assert repo_mol_cfg.chembl_exempt_macrocycles is False
    assert repo_mol_cfg.chembl_exempt_carbenes is False


def test_f10_isolated_ingestion_yaml_overrides_molecule_validation_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_ingestion={
            "ingestion": {
                "stages": {
                    "parse_visuals": {
                        "molecule": {
                            "validation": {
                                "validate_rdkit": True,
                                "enable_ocsr_oracle": True,
                                "max_retries": 0,
                                "enable_chembl_checks": False,
                                "chembl_severity_threshold": 8,
                                "chembl_exempt_macrocycles": True,
                                "chembl_exempt_carbenes": True,
                            }
                        }
                    }
                }
            }
        },
    )
    settings = Settings.load(config_path=cfg_dir, load_env_file=False)
    mol_val = settings.ingestion.stages.parse_visuals.molecule.validation
    assert mol_val.enable_chembl_checks is False
    assert mol_val.chembl_severity_threshold == 8
    assert mol_val.chembl_exempt_macrocycles is True
    assert mol_val.chembl_exempt_carbenes is True
    assert settings.ingestion.gemini.molecules.chembl_severity_threshold == 8


def test_f10_verify_entities_with_oracle_enable_chembl_toggle() -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    ent_flagged = ChemicalEntity(label="Rad1", smiles="[CH3]")
    findings_on = verify_entities_with_oracle(
        [ent_flagged],
        context="Radical Rad1.",
        enable_chembl=True,
    )
    assert len(findings_on) == 1
    assert findings_on[0].passed is False
    assert any("ChEMBL" in r for r in findings_on[0].reasons)

    ent_disabled = ChemicalEntity(label="Rad1", smiles="[CH3]")
    findings_off = verify_entities_with_oracle(
        [ent_disabled],
        context="Radical Rad1.",
        enable_chembl=False,
    )
    assert len(findings_off) == 1
    assert findings_off[0].passed is True
    assert ent_disabled.provenance_status == "unverified_valid"


def test_f10_validate_and_correct_entities_wires_chembl_toggle_and_severity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import validate_and_correct_entities

    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")

    def _load_ing_cfg(val_overrides: Dict[str, Any]) -> Any:
        sub = tmp_path / f"cfg_{len(list(tmp_path.iterdir()))}"
        cfg_dir = build_isolated_config_dir(
            sub,
            extra_ingestion={
                "ingestion": {
                    "stages": {
                        "parse_visuals": {
                            "molecule": {"validation": {"max_retries": 0, **val_overrides}}
                        }
                    }
                }
            },
        )
        return Settings.load(config_path=cfg_dir, load_env_file=False).ingestion

    # Severity 6 issue ([CH3]) is flagged at threshold 5, but allowed at threshold 7
    ent_strict = ChemicalEntity(label="Rad1", smiles="[CH3]")
    validate_and_correct_entities(
        [ent_strict],
        [],
        None,
        _load_ing_cfg({"enable_chembl_checks": True, "chembl_severity_threshold": 5}),
    )
    assert ent_strict.provenance_status == "mismatch_flagged"

    ent_relaxed = ChemicalEntity(label="Rad1", smiles="[CH3]")
    validate_and_correct_entities(
        [ent_relaxed],
        [],
        None,
        _load_ing_cfg({"enable_chembl_checks": True, "chembl_severity_threshold": 7}),
    )
    assert ent_relaxed.provenance_status == "unverified_valid"


def test_f10_validate_and_correct_entities_wires_macrocycle_and_carbene_exemptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
    from ae.ingestion.parsers.gemini.stages.rdkit_validation import validate_and_correct_entities

    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    cfg_dir = build_isolated_config_dir(
        tmp_path,
        extra_ingestion={
            "ingestion": {
                "stages": {
                    "parse_visuals": {
                        "molecule": {
                            "validation": {
                                "max_retries": 0,
                                "enable_chembl_checks": True,
                                "chembl_severity_threshold": 5,
                                "chembl_exempt_macrocycles": True,
                                "chembl_exempt_carbenes": True,
                            }
                        }
                    }
                }
            }
        },
    )
    ing_cfg = Settings.load(config_path=cfg_dir, load_env_file=False).ingestion

    # 12-membered cycloalkene triggers severity-5 crossed-bond warning unless macrocycle-exempt
    macrocycle_ent = ChemicalEntity(label="Mac1", smiles="C1C=CCCCCCCCCC1")
    # Diaminocarbene triggers severity-6 radical/carbene warning unless carbene-exempt
    carbene_ent = ChemicalEntity(label="Carb1", smiles="CN(C)[C]=N")

    validate_and_correct_entities([macrocycle_ent, carbene_ent], [], None, ing_cfg)
    assert macrocycle_ent.provenance_status == "unverified_valid"
    assert carbene_ent.provenance_status == "unverified_valid"


# ============================================================================
# F11: Coordination Complex Validation & InChI/InChIKey (6 cases)
# ============================================================================


def test_f11_validate_smiles_allow_coordination_complexes_partial_sanitization() -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_validators.chemistry import validate_smiles

    # Organometallic complexes requiring partial sanitization without SANITIZE_PROPERTIES
    coord_smiles = [
        "c1ccc(-c2ccccn2[Pt](Cl)Cl)cc1",
        "c1ccnc1->[Fe]",
        "c1ccc(N2=CC=CC=C2[Fe])cc1",
    ]
    for smi in coord_smiles:
        strict_res = validate_smiles(smi, allow_coordination_complexes=False)
        assert strict_res.valid is False

        coord_res = validate_smiles(smi, allow_coordination_complexes=True, canonicalize=True)
        assert coord_res.valid is True
        assert isinstance(coord_res.value, str) and len(coord_res.value) > 0


def test_f11_validate_smiles_skips_tautomer_enumerator_on_metal_graphs() -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_validators.chemistry import validate_smiles

    # Metal-chelate graph must canonicalize cleanly with canonicalize_tautomers=True
    chelate = "N->[Pt](<-N)(Cl)Cl"
    res = validate_smiles(
        chelate,
        canonicalize=True,
        canonicalize_tautomers=True,
        allow_coordination_complexes=True,
    )
    assert res.valid is True
    assert "[Pt]" in str(res.value)


def test_f11_compare_smiles_values_coordination_complexes() -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_validators.chemistry import compare_smiles_values

    matched, reason = compare_smiles_values(
        "N->[Pt](<-N)(Cl)Cl",
        "Cl[Pt](Cl)(<-N)<-N",
        allow_coordination_complexes=True,
    )
    assert matched is True
    assert reason is None

    mismatch, m_reason = compare_smiles_values(
        "c1ccc(-c2ccccn2[Pt](Cl)Cl)cc1",
        "c1ccc(-c2ccccn2[Pd](Cl)Cl)cc1",
        allow_coordination_complexes=True,
    )
    assert mismatch is False
    assert m_reason == "topology_mismatch"


def test_f11_inchi_validator_and_comparator() -> None:
    pytest.importorskip("rdkit")
    from ae.core.schema.domain_validators.chemistry import (
        compare_inchi_values,
        validate_inchi,
    )

    ethanol_inchi = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
    res = validate_inchi(ethanol_inchi, canonicalize=True)
    assert res.valid is True
    assert res.value == ethanol_inchi

    matched, reason = compare_inchi_values(ethanol_inchi, ethanol_inchi)
    assert matched is True
    assert reason is None

    # Registered lazily via FieldValidatorRegistry
    reg_res = validate_field_value(FieldValidatorSpec(name="inchi"), ethanol_inchi)
    assert reg_res.valid is True


def test_f11_inchikey_validator_and_connectivity_comparison() -> None:
    from ae.core.schema.domain_validators.chemistry import (
        compare_inchikey_values,
        validate_inchikey,
    )

    k1 = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    k2 = "LFQSCWFLJHTTHZ-BYPYZUCNSA-N"
    assert validate_inchikey(k1).valid is True
    assert validate_field_value(FieldValidatorSpec(name="inchikey"), k1).valid is True

    exact, reason = compare_inchikey_values(k1, k1)
    assert exact is True
    assert reason is None

    conn_only, conn_reason = compare_inchikey_values(k1, k2, connectivity_only=True)
    assert conn_only is True
    assert conn_reason is None


def test_f11_same_connectivity_fallback_on_empty_inchikey_for_dative_bonds() -> None:
    pytest.importorskip("rdkit")
    from rdkit import Chem

    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import same_connectivity

    mol_a = Chem.MolFromSmiles("N->[Pt](<-N)(Cl)Cl")
    mol_b = Chem.MolFromSmiles("Cl[Pt](Cl)(<-N)<-N")
    mol_c = Chem.MolFromSmiles("N->[Pt](<-N)(Br)Br")

    assert Chem.MolToInchiKey(mol_a) == ""
    assert same_connectivity(mol_a, mol_b) is True
    assert same_connectivity(mol_a, mol_c) is False


# ============================================================================
# F12: formulas_compatible & SMILES <-> Formula (5 cases)
# ============================================================================


def test_f12_formulas_compatible_hydrates_2h2o_and_nh2o() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("C4H6CuO4", "C4H6CuO4·2H2O") is True
    assert formulas_compatible("C4H10CuO6", "C4H6CuO4·2H2O") is True
    assert formulas_compatible("C10H16N2O8", "C10H16N2O8·nH2O") is True
    assert formulas_compatible("C10H16N2O9", "C10H16N2O8·nH2O") is False


def test_f12_formulas_compatible_salts_and_counterions() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("C10H16N2O8", "C10H16N2O8·2HCl") is True
    assert formulas_compatible("C7H6O2", "C7H6O2·HCl") is True
    assert formulas_compatible("C10H16N2O8", "C10H16N2O8·HBr") is True
    assert formulas_compatible("C10H16N2O8", "C10H16N2O9·2HCl") is False


def test_f12_formulas_compatible_hrms_adducts() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("C10H12N2O3", "C10H12N2O3Na", context="HRMS [M+Na]+") is True
    assert formulas_compatible("C10H12N2O3", "C10H13N2O3", context="HRMS [M+H]+") is True
    assert formulas_compatible("C10H12N2O3", "C10H16N3O3", context="ESI-MS [M+NH4]+") is True
    assert formulas_compatible("C10H12N2O3", "C10H12ClN2O3", context="ESI-MS [M+Cl]-") is True


def test_f12_formulas_compatible_metal_coordination_complexes() -> None:
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import formulas_compatible

    assert formulas_compatible("C10H10Fe", "C10H10Fe") is True
    assert formulas_compatible("Cl2H6N2Pt", "H6Cl2N2Pt") is True
    assert formulas_compatible("C4H6CuO4", "C4H6ZnO4") is False


def test_f12_verify_entities_with_oracle_smiles_formula_hydrate_and_adduct() -> None:
    pytest.importorskip("rdkit")
    from ae.ingestion.parsers.gemini.schemas import ChemicalEntity
    from ae.ingestion.parsers.gemini.stages.ocsr_oracle import verify_entities_with_oracle

    cu_hydrate = ChemicalEntity(label="Cu1", smiles="CC(=O)O[Cu]OC(=O)C")
    f_cu = verify_entities_with_oracle(
        [cu_hydrate],
        context="Compound Cu1 Anal. Calcd for C4H6CuO4·2H2O.",
    )
    assert len(f_cu) == 1
    assert f_cu[0].passed is True
    assert cu_hydrate.provenance_status == "verified_exact"

    adduct_ent = ChemicalEntity(label="1a", smiles="Nc1ccccc1")
    f_add = verify_entities_with_oracle(
        [adduct_ent],
        context="Compound 1a HRMS (ESI) calcd for C6H7NNa [M+Na]+.",
    )
    assert len(f_add) == 1
    assert f_add[0].passed is True
    assert adduct_ent.provenance_status == "verified_exact"


# ============================================================================
# F13: Decimal Comma & Extended Quantity Formats (6 cases)
# ============================================================================


def test_f13_field_spec_decimal_comma_in_dynamic_models() -> None:
    schema = SchemaConfig(
        name="eu_decimals",
        fields={
            "record_id": FieldSpec(type=str),
            "measurement": FieldSpec(
                type=float,
                decimal_separator=",",
                thousands_sep=False,
            ),
            "series": FieldSpec(
                type="list[float]",
                required=False,
                decimal_separator=",",
                thousands_sep=False,
            ),
        },
        compare_fields=["record_id", "measurement", "series"],
    )
    rec_cls, out_cls = create_all_models(schema)
    rec = rec_cls(record_id="R1", measurement="19,1", series=["1,5", "2,75"])
    out = out_cls(records=[rec])
    assert math.isclose(out.records[0].measurement, 19.1, rel_tol=1e-9)
    assert out.records[0].series == [1.5, 2.75]


def test_f13_create_row_converter_parses_decimal_comma_fields() -> None:
    schema = SchemaConfig(
        name="eu_converter",
        fields={
            "record_id": FieldSpec(type=str),
            "measurement": FieldSpec(
                type=float,
                decimal_separator=",",
                thousands_sep=False,
            ),
            "series": FieldSpec(
                type="list[float]",
                required=False,
                decimal_separator=",",
                thousands_sep=False,
            ),
        },
        compare_fields=["record_id", "measurement", "series"],
    )
    rec_cls, _ = create_all_models(schema)
    converter = create_row_converter(schema, rec_cls)

    row = pd.Series({"record_id": "R1", "measurement": "19,1", "series": "1,2; 3,4"})
    rec = converter(row)
    assert rec is not None
    assert math.isclose(rec.measurement, 19.1, rel_tol=1e-9)
    assert rec.series == [1.2, 3.4]


def test_f13_quantity_validators_decimal_comma_parse_validate_compare() -> None:
    parsed, err = parse_numeric_quantity("19,1", decimal_separator=",", thousands_sep=False)
    assert err is None
    assert parsed is not None
    assert math.isclose(parsed.value or 0.0, 19.1, rel_tol=1e-9)

    v_res = validate_numeric_quantity(
        "19,1",
        canonicalize=True,
        decimal_separator=",",
        thousands_sep=False,
    )
    assert v_res.valid is True
    assert v_res.value == "19.1"

    matched, reason = compare_numeric_quantity_values(
        "19,1",
        "19.1",
        decimal_separator=",",
        thousands_sep=False,
    )
    assert matched is True
    assert reason is None


def test_f13_field_spec_decimal_comma_with_numeric_quantity_validator() -> None:
    spec = FieldSpec(
        type=str,
        decimal_separator=",",
        thousands_sep=False,
        validators=["numeric_quantity"],
    )
    effective = spec.get_effective_validators()
    assert len(effective) == 1
    assert effective[0].params["decimal_separator"] == ","
    assert effective[0].params["thousands_sep"] is False

    res = validate_field_value(effective[0], "19,1")
    assert res.valid is True


def test_f13_extended_quantity_formats_scientific_and_percent() -> None:
    p_sci, err_sci = parse_numeric_quantity("1.5 × 10^-3")
    assert err_sci is None
    assert p_sci is not None
    assert math.isclose(p_sci.value or 0.0, 1.5e-3, rel_tol=1e-9)

    p_eu_sci, err_eu_sci = parse_numeric_quantity(
        "2,5 × 10^4", decimal_separator=",", thousands_sep=False
    )
    assert err_eu_sci is None
    assert p_eu_sci is not None
    assert math.isclose(p_eu_sci.value or 0.0, 25000.0, rel_tol=1e-9)

    res_pct = validate_numeric_quantity(
        "85,5%", canonicalize=True, decimal_separator=",", thousands_sep=False
    )
    assert res_pct.valid is True
    assert res_pct.value == "85.5%"


def test_f13_extended_units_lgk_percent_and_cfu_ml() -> None:
    for unit_str in ("lgK", "lg K", "%", "CFU/mL"):
        res = validate_unit(unit_str)
        assert res.valid is True, f"Expected unit {unit_str!r} to be valid: {res.error}"

    assert compare_unit_values("lg K", "lgK") == (True, None)
    assert compare_unit_values("CFU/mL", "CFU/mL") == (True, None)


# ============================================================================
# F14: Declarative dedup_key_fields & unit_pairs on SchemaConfig (5 cases)
# ============================================================================


def test_f14_schema_config_declarative_dedup_key_fields_and_unit_pairs() -> None:
    schema = SchemaConfig(
        name="declarative_f14",
        fields={
            "compound_id": FieldSpec(type=str, description="Compound identifier"),
            "assay": FieldSpec(type=str, description="Assay name"),
            "activity_value": FieldSpec(type=str, description="Numeric activity value"),
            "activity_unit": FieldSpec(type=str, description="Unit for activity value"),
        },
        compare_fields=["compound_id", "assay", "activity_value", "activity_unit"],
        dedup_key_fields=["compound_id", "assay"],
        unit_pairs=[("activity_value", "activity_unit")],
    )
    assert schema.dedup_key_fields == ["compound_id", "assay"]
    assert schema.unit_pairs == [("activity_value", "activity_unit")]
    assert schema.validate() == []
    schema.validate_or_raise()


def test_f14_schema_loader_yaml_round_trip_dedup_and_unit_pairs(tmp_path: Path) -> None:
    schema = SchemaConfig(
        name="yaml_rt_f14",
        fields={
            "record_id": FieldSpec(type=str, description="Record identifier"),
            "entity_label": FieldSpec(type=str, description="Entity label"),
            "ic50_value": FieldSpec(type=str, description="IC50 numeric value"),
            "ic50_unit": FieldSpec(type=str, description="IC50 unit"),
        },
        compare_fields=["record_id", "entity_label", "ic50_value", "ic50_unit"],
        dedup_key_fields=["record_id", "entity_label"],
        unit_pairs=[["ic50_value", "ic50_unit"]],
    )
    yaml_path = tmp_path / "f14_schema.yaml"
    save_schema_to_yaml(schema, yaml_path)
    reloaded = load_schema_from_yaml(yaml_path)

    assert reloaded.dedup_key_fields == ["record_id", "entity_label"]
    assert reloaded.unit_pairs == [("ic50_value", "ic50_unit")]
    assert reloaded.validate() == []


def test_f14_validation_hash_tracks_dedup_and_unit_pairs_preserving_schema_hash() -> None:
    fields = {
        "compound_id": FieldSpec(type=str),
        "val": FieldSpec(type=str),
        "unit": FieldSpec(type=str),
    }
    base = SchemaConfig(
        name="hash_f14",
        fields=fields,
        compare_fields=["compound_id", "val", "unit"],
    )
    with_meta = SchemaConfig(
        name="hash_f14",
        fields=fields,
        compare_fields=["compound_id", "val", "unit"],
        dedup_key_fields=["compound_id"],
        unit_pairs=[("val", "unit")],
    )
    assert base.get_schema_hash() == with_meta.get_schema_hash()
    assert base.get_validation_hash() != with_meta.get_validation_hash()


def test_f14_existing_config_schema_yaml_compatibility(frozen_schema_path: Path) -> None:
    repo_schema = load_schema_from_yaml(frozen_schema_path)
    assert repo_schema.dedup_key_fields is None
    assert repo_schema.unit_pairs is None
    assert repo_schema.get_schema_hash() == "671c8a3bda5c"
    rec_cls, out_cls = create_all_models(repo_schema)
    assert rec_cls is not None and out_cls is not None


def test_f14_wide_schema_unit_pairs_and_dedup_keys_create_models(tmp_path: Path) -> None:
    wide_spec = make_wide_schema_fields(20, include_complex=True)
    wide_spec["fields"]["sub_measurements"]["sub_fields"]["channel"]["description"] = "Channel"
    wide_spec["fields"]["sub_measurements"]["sub_fields"]["reading"]["description"] = "Reading"
    yaml_path = tmp_path / "wide_f14.yaml"
    yaml_path.write_text(render_schema_yaml("wide_f14", wide_spec), encoding="utf-8")

    loaded = load_schema_from_yaml(yaml_path)
    loaded.validate_or_raise()
    assert loaded.dedup_key_fields == ["record_id", "entity_label"]
    assert loaded.unit_pairs == [
        ("metric_a_value", "metric_a_unit"),
        ("metric_b_value", "metric_b_unit"),
    ]
    rec_cls, out_cls = create_all_models(loaded)
    out = out_cls(records=[rec_cls(record_id="R1", entity_label="E1", metric_a_value="10,5")])
    assert len(out.records) == 1


# ============================================================================
# F15: list / dict / SubRecord in SchemaConfig (5 cases)
# ============================================================================


def test_f15_loader_and_models_typed_list_and_dict_no_str_fallback(tmp_path: Path) -> None:
    yaml_path = tmp_path / "typed_containers.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "name": "typed_containers",
                "fields": {
                    "record_id": {"type": "str", "required": True},
                    "tags": {"type": "list[str]", "required": False},
                    "weights": {"type": "list[float]", "required": False},
                    "counts": {"type": "list[int]", "required": False},
                    "conditions": {"type": "dict[str, float]", "required": False},
                    "metadata": {"type": "dict[str, str]", "required": False},
                },
                "compare_fields": ["record_id", "tags", "weights", "counts", "conditions"],
                "float_tolerance": 0.05,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    schema = load_schema_from_yaml(yaml_path)
    assert schema.fields["tags"].type == list[str]
    assert schema.fields["weights"].type == list[float]
    assert schema.fields["counts"].type == list[int]
    assert schema.fields["conditions"].type == dict[str, float]
    assert schema.fields["metadata"].type == dict[str, str]

    models_tuple = create_all_models(schema)
    assert isinstance(models_tuple, tuple) and len(models_tuple) == 2
    rec_cls, out_cls = models_tuple

    # Both native dict and JSON-encoded dict string (DictJsonCoerce) validate cleanly
    rec = rec_cls(
        record_id="R1",
        tags=["a", "b"],
        weights=[0.25, 0.75],
        counts=[1, 2],
        conditions='{"T": 298.15, "P": 1.0}',
        metadata={"solvent": "water"},
    )
    out = out_cls(records=[rec])
    assert out.records[0].tags == ["a", "b"]
    assert out.records[0].weights == [0.25, 0.75]
    assert out.records[0].counts == [1, 2]
    assert out.records[0].conditions == {"T": 298.15, "P": 1.0}
    assert out.records[0].metadata == {"solvent": "water"}


def test_f15_subrecord_and_list_subrecord_yaml_round_trip_and_models(tmp_path: Path) -> None:
    schema = SchemaConfig(
        name="nested_subrecords",
        fields={
            "record_id": FieldSpec(type=str, required=True),
            "primary_peak": FieldSpec(
                type="SubRecord",
                required=False,
                sub_fields={
                    "channel": FieldSpec(type=str, required=True, description="Detector channel"),
                    "intensity": FieldSpec(type=float, required=True, description="Peak value"),
                },
            ),
            "measurements": FieldSpec(
                type="list[SubRecord]",
                required=False,
                sub_fields={
                    "channel": FieldSpec(type=str, required=True),
                    "reading": FieldSpec(type=float, required=True),
                },
            ),
        },
        compare_fields=["record_id", "primary_peak", "measurements"],
    )

    yaml_path = tmp_path / "subrecord_schema.yaml"
    save_schema_to_yaml(schema, yaml_path)
    reloaded = load_schema_from_yaml(yaml_path)

    assert reloaded.fields["primary_peak"].type == "SubRecord"
    assert reloaded.fields["measurements"].type == "list[SubRecord]"
    assert set(reloaded.fields["measurements"].sub_fields or {}) == {"channel", "reading"}

    rec_cls, out_cls = create_all_models(reloaded)
    json_schema = out_cls.model_json_schema()
    assert "$defs" in json_schema

    out = out_cls(
        records=[
            rec_cls(
                record_id="R1",
                primary_peak={"channel": "UV", "intensity": 0.91},
                measurements=[{"channel": "c1", "reading": 12.5}],
            )
        ]
    )
    assert out.records[0].primary_peak.channel == "UV"
    assert math.isclose(out.records[0].measurements[0].reading, 12.5, rel_tol=1e-9)


def test_f15_create_row_converter_list_dict_and_subrecord(tmp_path: Path) -> None:
    wide_spec = make_wide_schema_fields(12, include_complex=True)
    yaml_path = tmp_path / "converter_complex.yaml"
    yaml_path.write_text(render_schema_yaml("converter_complex", wide_spec), encoding="utf-8")

    schema = load_schema_from_yaml(yaml_path)
    rec_cls, _ = create_all_models(schema)
    converter = create_row_converter(schema, rec_cls)

    row = pd.Series(
        {
            "record_id": "R10",
            "entity_label": "Material-X",
            "tags": "alpha; beta",
            "conditions": json.dumps({"T": 300.0, "pH": 7.4}),
            "sub_measurements": json.dumps([{"channel": "ch1", "reading": 4.25}]),
        }
    )
    rec = converter(row)
    assert rec is not None
    assert rec.tags == ["alpha", "beta"]
    assert rec.conditions == {"T": 300.0, "pH": 7.4}
    assert len(rec.sub_measurements) == 1
    assert rec.sub_measurements[0].channel == "ch1"
    assert math.isclose(rec.sub_measurements[0].reading, 4.25, rel_tol=1e-9)


def test_f15_sanity_nested_basemodel_validation_and_grounding(tmp_path: Path) -> None:
    wide_spec = make_wide_schema_fields(12, include_complex=True)
    yaml_path = tmp_path / "sanity_complex.yaml"
    yaml_path.write_text(render_schema_yaml("sanity_complex", wide_spec), encoding="utf-8")

    schema = load_schema_from_yaml(yaml_path)
    rec_cls, out_cls = create_all_models(schema)

    valid_out = out_cls(
        records=[
            rec_cls(
                record_id="R1",
                entity_label="Sample A",
                tags=["optical", "thin-film"],
                conditions={"T": 298.0},
                sub_measurements=[{"channel": "UV-Vis", "reading": 1.23}],
            )
        ]
    )
    checked = validate_structured_output_sanity(
        valid_out,
        document_text="Sample A measured at T = 298 K on UV-Vis channel (reading 1.23).",
        output_model=out_cls,
        config=SanityCheckConfig(check_field_validators=True),
    )
    assert len(checked.records) == 1

    # Nested SubRecord corrupted character (U+FFFD) must be caught by sanity.py
    corrupt_out = out_cls(
        records=[
            rec_cls(
                record_id="R2",
                sub_measurements=[{"channel": "bad\ufffdchan", "reading": 1.0}],
            )
        ]
    )
    with pytest.raises(StructuredOutputSanityError) as exc_info:
        validate_structured_output_sanity(
            corrupt_out,
            document_text="Sample R2 channel measurement.",
            output_model=out_cls,
            config=SanityCheckConfig(check_field_validators=True),
        )
    assert "sub_measurements" in exc_info.value.field_names


def test_f15_config_schema_yaml_hash_and_load_schema_complete(frozen_config_dir: Path) -> None:
    bundle = load_schema_complete(
        frozen_config_dir / "schema.yaml",
        instruction_path=frozen_config_dir / "baseline_instruction.txt",
    )
    assert isinstance(bundle, ExtractionBundle)
    assert bundle.config.get_schema_hash() == "671c8a3bda5c"
    assert bundle.record_model is not None
    assert bundle.output_model is not None
    assert bundle.signature is not None
    assert callable(bundle.row_converter)


def test_batch21_bug104_yaml_and_pydantic_defaults_parity(
    monkeypatch: pytest.MonkeyPatch,
    frozen_config_dir: Path,
) -> None:
    """BUG-101/BUG-104: Pydantic defaults match config/*.yaml across extraction, semopt, core."""
    monkeypatch.setenv("GEMINI_API_KEY", "test-offline-key")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-offline-key")

    from ae.core.config.optimization_settings import (
        ExtractionConfig,
        ExtractionExecutionConfig,
        SemanticOptimizationConfig,
        SemanticOptimizationExecutionConfig,
    )
    from ae.semantic_optimization.graph import SemanticOptimizationGraph
    from ae.semantic_optimization.use_case import SemanticOptimizationRequest

    settings = Settings.load(config_path=frozen_config_dir, load_env_file=False)

    # 1. ExtractionExecutionConfig parity with config/extraction.yaml
    ext_def = ExtractionExecutionConfig()
    ext_yaml = settings.extraction.execution
    assert ext_def.max_tool_iterations == ext_yaml.max_tool_iterations == 8
    assert ext_def.enable_source_tracking is ext_yaml.enable_source_tracking is True
    assert ext_def.include_schema_descriptions is ext_yaml.include_schema_descriptions is True
    assert ExtractionConfig().enable_source_tracking is True

    # 2. SemanticOptimizationExecutionConfig / Request / Graph parity with
    # config/semantic_optimization.yaml
    sem_def = SemanticOptimizationExecutionConfig()
    sem_cfg_def = SemanticOptimizationConfig()
    sem_yaml = settings.semantic_optimization.execution
    assert sem_def.f1_threshold == sem_yaml.f1_threshold == 0.98
    assert sem_def.step_size == sem_yaml.step_size == 4
    assert sem_def.selection_metric == sem_yaml.selection_metric == "micro_f1"
    assert sem_cfg_def.f1_threshold == 0.98
    assert sem_cfg_def.step_size == 4
    assert sem_cfg_def.selection_metric == "micro_f1"

    migrated = SemanticOptimizationConfig.model_validate({"f1_threshold": 0.98})
    assert migrated.step_size == 4
    assert migrated.selection_metric == "micro_f1"

    req = SemanticOptimizationRequest(
        task_name="t",
        doc_ids=["d1"],
        gt_path=Path("gt.csv"),
        ingestion_dir=Path("ing"),
        baseline_prompt_path=Path("base.txt"),
        schema_path=Path("schema.yaml"),
    )
    assert req.f1_threshold == 0.98
    assert req.step_size == 4
    assert req.selection_metric == "micro_f1"

    import inspect

    sig = inspect.signature(SemanticOptimizationGraph.__init__)
    assert sig.parameters["f1_threshold"].default == 0.98

    # 3. core.yaml and semantic_optimization.yaml match PathsConfig & SemOpt defaults
    core_raw = yaml.safe_load((frozen_config_dir / "core.yaml").read_text(encoding="utf-8"))
    paths_raw = core_raw.get("paths", {})
    for key in (
        "dataset",
        "pdf_dir",
        "ground_truth_file",
        "splits_file",
        "ingestion_dir",
        "generated_prompt_file",
        "generated_schema_file",
        "agents_dir",
        "extracted_dir",
        "chart_prompt_file",
        "config_dir",
    ):
        assert key in paths_raw
    paths_def = PathsConfig()
    assert Path(paths_raw["config_dir"]) == paths_def.config_dir
    assert Path(paths_raw["chart_prompt_file"]) == paths_def.chart_prompt_file
    assert Path(paths_raw["pdf_dir"]) == paths_def.pdf_dir
    assert Path(paths_raw["ground_truth_file"]) == paths_def.ground_truth_file
    assert Path(paths_raw["splits_file"]) == paths_def.splits_file
    assert Path(paths_raw["ingestion_dir"]) == paths_def.ingestion_dir
    assert Path(paths_raw["generated_prompt_file"]) == paths_def.generated_prompt_file
    assert Path(paths_raw["generated_schema_file"]) == paths_def.generated_schema_file
    assert Path(paths_raw["agents_dir"]) == paths_def.agents_dir
    assert Path(paths_raw["extracted_dir"]) == paths_def.extracted_dir

    sem_raw = yaml.safe_load(
        (frozen_config_dir / "semantic_optimization.yaml").read_text(encoding="utf-8")
    )
    sem_exec_raw = sem_raw.get("semantic_optimization", {}).get("execution", {})
    assert Path(sem_exec_raw["artifacts_dir"]) == sem_def.artifacts_dir
    assert Path(sem_exec_raw["corrected_gt_file"]) == sem_def.corrected_gt_file


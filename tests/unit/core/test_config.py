from pathlib import Path
from unittest.mock import patch

import pytest

from ae import Settings
from ae.core.config import ApiConfig


@pytest.mark.unit
class TestConfigSettings:
    """Consolidated unit tests for Settings configuration."""

    def test_api_config_fields(self):
        """Test ApiConfig loading and validation of base_url."""
        cfg = ApiConfig(max_tokens=256, base_url="https://test.api")
        assert cfg.base_url == "https://test.api"

        cfg_none = ApiConfig(max_tokens=256)
        assert cfg_none.base_url is None

    def test_openrouter_api_key_loading(self, tmp_path: Path, monkeypatch):
        """Test Settings loads OPENROUTER_API_KEY from environment."""
        # Clear all API key env vars first, then set only OPENROUTER_API_KEY
        for key in ["OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"]:
            monkeypatch.delenv(key, raising=False)
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-key-12345")

        # Create config file content
        config_content = f"""
project:
  log_level: INFO
paths:
  pdf_dir: {tmp_path}/pdf
  ingestion_dir: {tmp_path}/parsed
  ground_truth_dir: {tmp_path}/ground_truth
  splits_file: {tmp_path}/splits.json
  agents_dir: {tmp_path}/agents
  extracted_dir: {tmp_path}/extractions
task:
  name: test
llm:
  student:
    provider: "api"
    model: "openrouter/qwen/qwen3.5-397b-a17b"
    timeout: 60
    max_retries: 1
    temperature: 0.0
    rate_limit_delay: 0.0
    top_p: 0.1
    enable_cache: false
    ollama:
      num_ctx: 1024
      num_predict: 256
      repeat_penalty: 1.0
      repeat_last_n: 64
      stream: false
    api:
      max_tokens: 256
  teacher:
    provider: "api"
    model: "openrouter/qwen/qwen3.5-397b-a17b"
    timeout: 60
    max_retries: 1
    temperature: 0.5
    rate_limit_delay: 0.0
    top_p: 0.9
    enable_cache: false
    ollama:
      num_ctx: 1024
      num_predict: 256
      repeat_penalty: 1.0
      repeat_last_n: 64
      stream: false
    api:
      max_tokens: 256
parsing:
  gemini:
    defaults:
      model: "gemini-3.8-flash"
  visual_extraction:
    enabled: false
    chart_extraction:
      enabled: false
      threshold: 0.6
    molecule_extraction:
      enabled: false
      threshold: 0.6
  overwrite: false
syntactic_optimization:
  total_load: 10
  train_split: 5
  num_candidates: 2
  num_trials: 1
  max_bootstrapped_demos: 1
  max_labeled_demos: 1
  minibatch: false
  minibatch_size: 1
  view_data_batch_size: 1
  metric_threshold: 0.5
  init_temperature: 0.5
  random_seed: 42
  verbose: false
  use_cache: false
  max_errors: 5
extraction:
  enable_cache: false
cache:
  disk_size_limit_bytes: 1000000
  memory_max_entries: 100
circuit_breaker:
  failure_threshold: 3
  reset_timeout: 30.0
  half_open_max_calls: 1
"""
        config_file = tmp_path / "config_mono.yaml"
        config_file.write_text(config_content)

        # Split into modular files inside config directory
        config_dir = tmp_path / "config"
        from tests.conftest import _split_config
        _split_config(config_file, config_dir)

        # Load settings and verify openrouter_api_key resolved
        settings = Settings.load(config_path=config_dir, load_env_file=False)
        assert settings.openrouter_api_key is not None
        assert settings.openrouter_api_key.get_secret_value() == "sk-or-test-key-12345"

    def test_settings_validation_errors(self, tmp_path: Path):
        """Test configuration requirement and validation rules."""
        # Load with a file path instead of directory should raise ValueError
        temp_file = tmp_path / "file.yaml"
        temp_file.write_text("invalid")
        with pytest.raises(ValueError, match="Configuration path must be a directory"):
            Settings.load(config_path=temp_file)

        # Load nonexistent config file should raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            Settings.load(config_path=tmp_path / "nonexistent")

    def test_settings_version_upgrades(self, tmp_path: Path):
        """Test that missing or older version is automatically upgraded to 1."""
        from ae.core.config.loader import load_settings

        # 1. Missing version
        dir1 = tmp_path / "missing_version"
        dir1.mkdir()
        (dir1 / "core.yaml").write_text("project:\n  log_level: INFO\n")

        from ae.core.config.loader import logger as loader_logger
        with patch.object(loader_logger, "warning") as mock_warning:
            res = load_settings(config_path=dir1, load_env_file=False)
            assert res["version"] == 1
            mock_warning.assert_any_call(
                "Configuration version is missing. Automatically upgrading to version 1 schema."
            )

        # 2. Older version (0)
        dir2 = tmp_path / "older_version"
        dir2.mkdir()
        (dir2 / "core.yaml").write_text("version: 0\nproject:\n  log_level: INFO\n")

        with patch.object(loader_logger, "info") as mock_info:
            res = load_settings(config_path=dir2, load_env_file=False)
            assert res["version"] == 1
            mock_info.assert_any_call("Upgrading configuration schema from version 0 to 1")

    def test_settings_newer_version_error(self, tmp_path: Path):
        """Test that a newer schema version raises a ValueError."""
        from ae.core.config.loader import load_settings

        dir3 = tmp_path / "newer_version"
        dir3.mkdir()
        (dir3 / "core.yaml").write_text("version: 2\nproject:\n  log_level: INFO\n")

        with pytest.raises(
            ValueError, match="Configuration version 2 is newer than supported version 1"
        ):
            load_settings(config_path=dir3, load_env_file=False)



    def test_extraction_agent_thinking_level_default_and_yaml(self):
        from ae.core.config.optimization_settings import ExtractionConfig, ExtractionExecutionConfig

        assert ExtractionExecutionConfig().agent_thinking_level == "low"
        cfg = ExtractionConfig()
        assert cfg.agent_thinking_level == "low"
        cfg.agent_thinking_level = "minimal"
        assert cfg.execution.agent_thinking_level == "minimal"

        settings = Settings.load(load_env_file=False)
        assert settings.extraction.agent_thinking_level == "low"

    def test_semantic_optimization_and_legacy_migrations(self):
        from ae.core.config.optimization_settings import IngestionConfig, SemanticOptimizationConfig

        # 1. ApiConfig exposes response_format
        api_cfg = ApiConfig(max_tokens=256, response_format={"type": "json_object"})
        assert api_cfg.response_format == {"type": "json_object"}

        # 2. SemanticOptimizationConfig legacy migration accepts min_enum_doc_support &
        # pareto_regression_threshold
        re_cfg = SemanticOptimizationConfig.model_validate(
            {
                "min_enum_doc_support": 3,
                "pareto_regression_threshold": 0.02,
            }
        )
        assert re_cfg.min_enum_doc_support == 3
        assert re_cfg.pareto_regression_threshold == 0.02

        # 3. config/semantic_optimization.yaml exposes both fields via Settings.load
        settings = Settings.load(load_env_file=False)
        assert settings.semantic_optimization.min_enum_doc_support == 4
        assert settings.semantic_optimization.pareto_regression_threshold == 0.01

        # 4. IngestionConfig legacy migration preserves enable_ocsr_oracle
        ing_cfg = IngestionConfig.model_validate(
            {
                "gemini": {
                    "molecules": {
                        "validate_rdkit": True,
                        "enable_ocsr_oracle": False,
                        "max_rdkit_retries": 2,
                    }
                }
            }
        )
        assert ing_cfg.stages.parse_visuals.molecule.validation.enable_ocsr_oracle is False
        assert ing_cfg.gemini.molecules.enable_ocsr_oracle is False

    def test_llm_config_optional_semantic_judge_fallback_and_override(self, monkeypatch):
        from ae.core.config.llm_settings import ApiConfig, LLMConfig, LLMInstanceConfig

        student_cfg = LLMInstanceConfig(
            provider="gemini",
            model="gemini-3.8-flash",
            max_retries=2,
            temperature=0.0,
            top_p=0.95,
            enable_cache=False,
        )
        llm_default = LLMConfig(student=student_cfg)
        assert llm_default.semantic_judge == student_cfg

        judge_cfg = LLMInstanceConfig(
            provider="api",
            model="google/gemma-4-31b-it",
            timeout=60,
            max_retries=2,
            temperature=0.0,
            rate_limit_delay=0.0,
            top_p=0.95,
            enable_cache=False,
            api=ApiConfig(max_tokens=1024, api_key="sk-or-test"),
        )
        llm_override = LLMConfig(student=student_cfg, semantic_judge=judge_cfg)
        assert llm_override.semantic_judge is not None
        assert llm_override.semantic_judge.model == "google/gemma-4-31b-it"

    def test_paths_config_resolve_dataset_and_settings_isolation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from ae.core.config.paths_settings import PathsConfig

        # 1. Traversal and empty/None rejection
        for bad_ds in ("../escape", "a/b", r"a\b", ".", "..", "foo..bar", "", "   ", None):
            with pytest.raises(ValueError, match="Invalid dataset name"):
                PathsConfig(dataset=bad_ds)
            if bad_ds is not None:
                with pytest.raises(ValueError, match="Invalid dataset name"):
                    PathsConfig().resolve_dataset(dataset=bad_ds)

        # 2. Conventional layout discovery (pdfs/, single csv, splits.json, optional schema/prompt)
        ds_root = tmp_path / "custom_ds"
        (ds_root / "pdfs").mkdir(parents=True)
        (ds_root / "ground_truth").mkdir()
        (ds_root / "ground_truth" / "records.csv").write_text("a\n1\n", encoding="utf-8")
        (ds_root / "splits.json").write_text('{"train": [], "val": []}', encoding="utf-8")
        (ds_root / "schema.yaml").write_text("name: ds\n", encoding="utf-8")
        (ds_root / "prompts").mkdir()
        (ds_root / "prompts" / "baseline_instruction.txt").write_text("Prompt", encoding="utf-8")

        resolved = PathsConfig().resolve_dataset(dataset_root=ds_root, base_dir=tmp_path)
        assert resolved.dataset == "custom_ds"
        assert resolved.pdf_dir == ds_root / "pdfs"
        assert resolved.ground_truth_file == ds_root / "ground_truth" / "records.csv"
        assert resolved.splits_file == ds_root / "splits.json"
        assert resolved.schema_file == ds_root / "schema.yaml"
        assert resolved.baseline_prompt_file == ds_root / "prompts" / "baseline_instruction.txt"
        assert resolved.ingestion_dir == tmp_path / "data" / "interim" / "custom_ds" / "ingestion"
        assert (
            resolved.generated_prompt_file
            == tmp_path
            / "data"
            / "interim"
            / "custom_ds"
            / "semantic_optimization"
            / "generated_instruction.txt"
        )
        assert resolved.agents_dir == tmp_path / "data" / "processed" / "custom_ds" / "agents"
        assert resolved.extracted_dir == tmp_path / "data" / "processed" / "custom_ds" / "extracted"

        # 3. Relative dataset_root="." falls back to resolved directory name cleanly
        dot_dir = tmp_path / "dot_dataset"
        dot_dir.mkdir()
        monkeypatch.chdir(dot_dir)
        resolved_dot = PathsConfig().resolve_dataset(dataset_root=".", base_dir=tmp_path)
        assert resolved_dot.dataset == "dot_dataset"

        # 4. Settings.load(dataset=...) & Settings.apply_dataset sync semantic_optimization paths
        base_settings = Settings.load(load_env_file=False)
        assert base_settings.paths.dataset == "chelate_metal_complexes"
        assert base_settings.paths.agents_dir.name == "agents"
        assert "chelate_metal_complexes" in base_settings.paths.agents_dir.parts

        ds_settings = Settings.load(load_env_file=False, dataset="unit_iso_ds")
        assert ds_settings.paths.dataset == "unit_iso_ds"
        assert ds_settings.ingestion.ingestion_dir == ds_settings.paths.ingestion_dir
        assert (
            ds_settings.semantic_optimization.execution.artifacts_dir
            == ds_settings.paths.generated_prompt_file.parent
        )
        assert (
            ds_settings.semantic_optimization.execution.corrected_gt_file
            == ds_settings.paths.generated_prompt_file.parent / "ground_truth_corrected.csv"
        )

        # 5. Sequential apply_dataset(ds1 -> ds2) resets optional files to pre-dataset base
        ds1 = tmp_path / "seq_ds1"
        ds2 = tmp_path / "seq_ds2"
        ds1.mkdir()
        ds2.mkdir()
        (ds1 / "schema.yaml").write_text("name: ds1\n", encoding="utf-8")
        (ds1 / "baseline_instruction.txt").write_text("ds1 prompt", encoding="utf-8")
        (ds1 / "chart_instruction.txt").write_text("ds1 chart", encoding="utf-8")

        seq_settings = Settings.load(load_env_file=False)
        orig_schema = seq_settings.paths.schema_file
        orig_baseline = seq_settings.paths.baseline_prompt_file
        orig_chart = seq_settings.paths.chart_prompt_file

        seq_settings.apply_dataset(dataset_root=ds1)
        assert seq_settings.paths.schema_file == ds1 / "schema.yaml"
        assert seq_settings.paths.baseline_prompt_file == ds1 / "baseline_instruction.txt"
        assert seq_settings.paths.chart_prompt_file == ds1 / "chart_instruction.txt"

        seq_settings.apply_dataset(dataset_root=ds2)
        assert seq_settings.paths.dataset == "seq_ds2"
        assert seq_settings.paths.schema_file == orig_schema
        assert seq_settings.paths.baseline_prompt_file == orig_baseline
        assert seq_settings.paths.chart_prompt_file == orig_chart

    def test_m1_config_extensions_and_r7_invariants(self):
        from ae.core.config.optimization_settings import (
            ExtractionConfig,
            IngestionConfig,
            MoleculeValidationConfig,
            SemanticOptimizationConfig,
        )

        # Default models
        mv = MoleculeValidationConfig()
        assert mv.enable_chembl_checks is True
        assert mv.chembl_severity_threshold == 5
        assert mv.chembl_exempt_macrocycles is False
        assert mv.chembl_exempt_carbenes is False

        sem = SemanticOptimizationConfig()
        assert sem.column_batch_size == 10
        assert sem.min_train_docs == 6
        assert sem.strict_f1_threshold == 0.90
        assert sem.residual_min_col_f1 == 0.90
        assert sem.tier_4a_model is None

        ext = ExtractionConfig()
        assert ext.agent_llm is None
        assert ext.repair_llm is None
        assert ext.execution.structured_output_batch_size == 0

        ing = IngestionConfig()
        assert ing.execution.use_batch_api is False

        # Production YAML config invariants
        settings = Settings.load(load_env_file=False)
        assert settings.extraction.execution.structured_output_batch_size == 20
        assert settings.extraction.execution.manifest_first_batching is False
        assert settings.extraction.execution.manifest_batch_size == 20
        assert settings.ingestion.execution.use_batch_api is False
        tier_4a = settings.semantic_optimization.tier_4a_model
        assert tier_4a is not None
        assert tier_4a.provider == "gemini"
        assert tier_4a.model == "gemini-3.8-flash"
        assert tier_4a.gemini is not None
        assert tier_4a.gemini.thinking_level == "low"
        assert settings.semantic_optimization.execution.column_batch_size == 10
        assert settings.semantic_optimization.execution.min_train_docs == 6
        assert settings.semantic_optimization.execution.strict_f1_threshold == 0.90
        assert settings.semantic_optimization.execution.residual_min_col_f1 == 0.90
        mol_val = settings.ingestion.stages.parse_visuals.molecule.validation
        assert mol_val.enable_chembl_checks is True
        assert mol_val.chembl_severity_threshold == 5
        assert mol_val.chembl_exempt_macrocycles is True
        assert mol_val.chembl_exempt_carbenes is True

    def test_visual_domain_profile_propagation_and_dataset_switching(self, tmp_path: Path):
        from ae.core.config.optimization_settings import IngestionConfig
        from ae.core.schema.config import VisualDomainProfileConfig

        assert IngestionConfig().visual_domain_profile is None
        nano_ing = IngestionConfig(visual_domain_profile="nanomaterials")
        assert isinstance(nano_ing.visual_domain_profile, VisualDomainProfileConfig)
        assert nano_ing.visual_domain_profile.keep_microscopy is True
        with pytest.raises(ValueError, match="Unknown visual_domain_profile"):
            IngestionConfig(visual_domain_profile="unknown_profile_xyz")

        # Settings.load propagates schema.visual_domain_profile and resets across apply_dataset
        import yaml

        cfg_dir = tmp_path / "cfg"
        cfg_dir.mkdir()
        base_cfg = Path("config")
        for fname in (
            "ingestion.yaml",
            "extraction.yaml",
            "syntactic_optimization.yaml",
            "semantic_optimization.yaml",
        ):
            (cfg_dir / fname).write_text((base_cfg / fname).read_text(encoding="utf-8"))
        core_data = yaml.safe_load((base_cfg / "core.yaml").read_text(encoding="utf-8"))
        core_data["paths"] = {
            "schema_file": str(cfg_dir / "schema.yaml"),
            "baseline_prompt_file": str(cfg_dir / "baseline_instruction.txt"),
            "pdf_dir": str(tmp_path / "data" / "raw" / "pdf"),
            "ground_truth_file": str(tmp_path / "data" / "raw" / "gt.csv"),
            "splits_file": str(tmp_path / "data" / "raw" / "splits.json"),
            "ingestion_dir": str(tmp_path / "data" / "interim" / "ingestion"),
            "generated_prompt_file": str(
                tmp_path / "data" / "interim" / "semopt" / "generated_instruction.txt"
            ),
            "agents_dir": str(tmp_path / "data" / "processed" / "agents"),
            "extracted_dir": str(tmp_path / "data" / "processed" / "extracted"),
        }
        (cfg_dir / "core.yaml").write_text(yaml.safe_dump(core_data), encoding="utf-8")
        (cfg_dir / "baseline_instruction.txt").write_text("Baseline", encoding="utf-8")
        (cfg_dir / "schema.yaml").write_text(
            "name: s0\nfields:\n  id:\n    type: str\ncompare_fields:\n  - id\n"
            "float_tolerance: 0.05\nvisual_domain_profile: organic_molecules\n",
            encoding="utf-8",
        )

        s = Settings.load(config_path=cfg_dir, load_env_file=False)
        assert isinstance(s.ingestion.visual_domain_profile, VisualDomainProfileConfig)
        assert s.ingestion.visual_domain_profile.name == "organic_molecules"
        assert s.ingestion.visual_domain_profile.keep_microscopy is False

        ds_nano = tmp_path / "ds_nano"
        ds_plain = tmp_path / "ds_plain"
        ds_nano.mkdir()
        ds_plain.mkdir()
        (ds_nano / "schema.yaml").write_text(
            "name: s1\nfields:\n  id:\n    type: str\ncompare_fields:\n  - id\n"
            "float_tolerance: 0.05\nvisual_domain_profile: nanomaterials\n",
            encoding="utf-8",
        )
        (ds_plain / "schema.yaml").write_text(
            "name: s2\nfields:\n  id:\n    type: str\ncompare_fields:\n  - id\n"
            "float_tolerance: 0.05\n",
            encoding="utf-8",
        )

        s.apply_dataset(dataset_root=ds_nano)
        assert s.ingestion.visual_domain_profile is not None
        assert s.ingestion.visual_domain_profile.name == "nanomaterials"
        assert s.ingestion.visual_domain_profile.keep_microscopy is True

        s.apply_dataset(dataset_root=ds_plain)
        assert s.ingestion.visual_domain_profile is None

    def test_apply_api_keys_openrouter_default_api_null_and_tier4a(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        (
            "BUG-016: _apply_api_keys prioritizes OpenRouter when base_url omitted, handles api: "
            "null, and resolves tier_4a_model keys."
        )
        from ae.core.config.llm_settings import ApiConfig, ConfigurableModelSpec
        from ae.core.config.loader import _apply_api_keys
        from ae.core.config.optimization_settings import SemanticOptimizationConfig

        for var in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
            monkeypatch.delenv(var, raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-111")
        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-222")
        monkeypatch.setenv("GEMINI_API_KEY", "sk-gem-333")

        cfg_data = {
            "syntactic_optimization": {
                "llm": {
                    "student": {
                        "provider": "api",
                        "model": "google/gemma-4-31b-it",
                        "api": {"max_tokens": 256},
                    },
                    "teacher": {
                        "provider": "api",
                        "model": "qwen/qwen3.5-397b-a17b",
                        "api": None,
                    },
                    "semantic_judge": {
                        "provider": "api",
                        "model": "gpt-4o",
                        "api": {"max_tokens": 256, "base_url": "https://api.openai.com/v1"},
                    },
                }
            }
        }
        _apply_api_keys(cfg_data)
        assert cfg_data["syntactic_optimization"]["llm"]["student"]["api"]["api_key"] == "sk-or-222"
        assert cfg_data["syntactic_optimization"]["llm"]["teacher"]["api"]["api_key"] == "sk-or-222"
        assert (
            cfg_data["syntactic_optimization"]["llm"]["semantic_judge"]["api"]["api_key"]
            == "sk-openai-111"
        )

        sem_gem = SemanticOptimizationConfig(
            tier_4a_model=ConfigurableModelSpec(provider="gemini", model="gemini-3.8-flash")
        )
        gem_inst = sem_gem.get_tier_4a_llm_config()
        assert gem_inst is not None and gem_inst.gemini is not None
        assert gem_inst.gemini.api_key.get_secret_value() == "sk-gem-333"

        sem_oai = SemanticOptimizationConfig(
            tier_4a_model=ConfigurableModelSpec(
                provider="api",
                model="gpt-4o-mini",
                api=ApiConfig(max_tokens=512, base_url="https://api.openai.com/v1"),
            )
        )
        oai_inst = sem_oai.get_tier_4a_llm_config()
        assert oai_inst is not None and oai_inst.api is not None
        assert oai_inst.api.api_key.get_secret_value() == "sk-openai-111"

    def test_bug053_paths_isolation_migration_and_semantic_judge_union(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        (
            "BUG-053: core.yaml paths, _resolve_paths scope, apply_dataset fallback, "
            "ExtractionConfig migration, semantic_judge Union."
        )
        import yaml

        from ae.core.config.loader import _resolve_paths
        from ae.core.config.optimization_settings import ExtractionConfig

        ext_cwd = tmp_path / "other_cwd"
        ext_cwd.mkdir()
        monkeypatch.chdir(ext_cwd)
        s = Settings.load(load_env_file=False)
        assert s.paths.generated_schema_file.is_absolute()
        assert s.paths.chart_prompt_file.is_absolute()
        assert s.paths.config_dir.is_absolute()

        res = _resolve_paths(
            {
                "paths": {"pdf_dir": "data/pdf", "dataset": "ds1"},
                "semantic_optimization": {"model": {"model": "x-ai/grok-4"}},
                "extra": {"unit": "mg/mL"},
            },
            tmp_path,
        )
        assert res["paths"]["pdf_dir"] == str(tmp_path / "data/pdf")
        assert res["semantic_optimization"]["model"]["model"] == "x-ai/grok-4"
        assert res["extra"]["unit"] == "mg/mL"

        cfg = ExtractionConfig.model_validate(
            {"enable_cache": True, "enable_source_tracking": True, "manifest_first_batching": True}
        )
        assert cfg.enable_source_tracking is True
        assert cfg.manifest_first_batching is True

        repo_root = Path(__file__).resolve().parents[3]
        custom_dir = tmp_path / "custom_cfg"
        custom_dir.mkdir()
        for fn in (
            "core.yaml",
            "ingestion.yaml",
            "extraction.yaml",
            "syntactic_optimization.yaml",
            "semantic_optimization.yaml",
        ):
            (custom_dir / fn).write_text((repo_root / "config" / fn).read_text(encoding="utf-8"))
        core_d = yaml.safe_load((custom_dir / "core.yaml").read_text(encoding="utf-8"))
        core_d["semantic_judge"] = {"provider": "gemini", "model": "gemini-3.8-flash"}
        (custom_dir / "core.yaml").write_text(yaml.safe_dump(core_d), encoding="utf-8")
        s2 = Settings.load(config_path=custom_dir, load_env_file=False, dataset="ds1")
        assert s2.paths.ingestion_dir == repo_root / "data" / "interim" / "ds1" / "ingestion"
        j = s2.get_semantic_judge_llm_config()
        assert j is not None and j.timeout == 120 and j.rate_limit_delay == pytest.approx(1.0)



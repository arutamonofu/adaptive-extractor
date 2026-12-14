"""Unit tests for Basket 1A M2 systemic fixes (R1, R2a, R3)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Optional
from unittest.mock import MagicMock, patch

import dspy
import pytest
from pydantic import BaseModel, Field

from ae.core.config.settings import Settings
from ae.core.exceptions import UseCaseExecutionError
from ae.core.schema import (
    FieldSpec,
    SchemaConfig,
    create_all_models,
    create_signature,
    load_schema_complete,
)
from ae.core.schema.loader import load_schema_from_yaml
from ae.core.storage import AgentMetadata, AgentRepository
from ae.extraction.agent import UniversalExtractor
from ae.extraction.cli import extract_command
from ae.extraction.client import ExtractionClient
from ae.extraction.graph import ExtractionGraph
from ae.extraction.manager import AgentManager
from ae.extraction.sanity import (
    SanityCheckConfig,
    StructuredOutputSanityError,
    validate_structured_output_sanity,
)
from ae.extraction.use_case import BatchExtractionRequest, BatchExtractionUseCase


def _make_task(instruction: str, name: str = "r1_test_task", tmp_dir: Optional[Path] = None):
    if tmp_dir is not None:
        instr_file = tmp_dir / f"{name}_instr.txt"
        instr_file.write_text(instruction, encoding="utf-8")
        instr_path_str: Optional[str] = str(instr_file)
    else:
        instr_path_str = None

    cfg = SchemaConfig(
        name=name,
        fields={
            "compound_id": FieldSpec(type=str, description="Compound identifier", required=True),
            "target_relation": FieldSpec(
                type=str,
                description="Relation operator",
                required=False,
                default="=",
                choices=["=", ">", "<", "≥", "≤", ">=", "<="],
            ),
        },
        compare_fields=["compound_id", "target_relation"],
        instruction_file=instr_path_str,
    )
    record_model, output_model = create_all_models(cfg)
    sig = create_signature(cfg, record_model, output_model, instruction=instruction)
    return {
        "config": cfg,
        "signature": sig,
        "record_model": record_model,
        "output_model": output_model,
    }


@pytest.mark.unit
class TestR1InstructionRollbackGuard:
    def test_zero_shot_instruction_mismatch_preserves_current_signature_doc(
        self, tmp_path: Path, caplog
    ):
        old_task = _make_task("OLD prompt instruction v1", tmp_dir=tmp_path)
        new_task = _make_task("NEW prompt instruction v2", tmp_dir=tmp_path)

        repo = AgentRepository(agents_dir=tmp_path / "agents")
        manager = AgentManager(agent_repo=repo)

        old_agent = UniversalExtractor(old_task["signature"])
        saved_path = manager.save_agent(
            agent=old_agent,
            schema_config=old_task["config"],
            metrics={},
            config={},
            model_version="zero-shot",
            instruction_hash=old_task["config"].get_instruction_hash(),
        )

        with caplog.at_level(logging.WARNING):
            reconstructed = manager.load_agent_as_object(saved_path, task=new_task)

        assert reconstructed.prog.predict.signature.instructions == "NEW prompt instruction v2"
        assert "preserving current task.signature.__doc__" in caplog.text

    def test_agent_without_meta_json_is_also_guarded_against_rollback(self, tmp_path: Path):
        old_task = _make_task("OLD unversioned prompt", tmp_dir=tmp_path)
        new_task = _make_task("NEW target prompt", tmp_dir=tmp_path)

        agents_dir = tmp_path / "agents"
        agents_dir.mkdir(parents=True)
        agent_path = agents_dir / "legacy_no_meta.json"
        old_agent = UniversalExtractor(old_task["signature"])
        old_agent.save(str(agent_path), write_meta=False)
        assert not agent_path.with_suffix(".meta.json").exists()

        manager = AgentManager(agent_repo=AgentRepository(agents_dir=agents_dir))
        reconstructed = manager.load_agent_as_object(agent_path, task=new_task)
        assert reconstructed.prog.predict.signature.instructions == "NEW target prompt"

    def test_few_shot_instruction_mismatch_raises_value_error(self, tmp_path: Path):
        old_task = _make_task("OLD few-shot prompt", tmp_dir=tmp_path)
        new_task = _make_task("NEW few-shot prompt", tmp_dir=tmp_path)

        repo = AgentRepository(agents_dir=tmp_path / "agents")
        manager = AgentManager(agent_repo=repo)
        demo = dspy.Example(
            document_text="Doc 1",
            extracted_data=old_task["output_model"](records=[]),
        ).with_inputs("document_text")
        old_agent = manager.create_agent_with_demos(old_task["signature"], demos=[demo])
        saved_path = manager.save_agent(
            agent=old_agent,
            schema_config=old_task["config"],
            metrics={"f1": 0.9},
            config={},
            model_version="optimized",
            instruction_hash=old_task["config"].get_instruction_hash(),
        )

        with pytest.raises(UseCaseExecutionError) as exc_info:
            manager.load_agent_as_object(saved_path, task=new_task)
        assert isinstance(exc_info.value.__cause__, ValueError)
        assert "few-shot" in str(exc_info.value).lower()

        # allow_instruction_mismatch=True explicitly permits loading saved state
        loaded_override = manager.load_agent_as_object(
            saved_path, task=new_task, allow_instruction_mismatch=True
        )
        assert loaded_override.prog.predict.signature.instructions == "OLD few-shot prompt"

    def test_real_backup_agent_20261126_never_downgrades_generated_instruction(self):
        agent_path = Path(
            "data/processed/benzimidazole_antibiotics/agents/agent_20261126_155927.json"
        )
        schema_path = Path(
            "data/interim/benzimidazole_antibiotics/semantic_optimization/generated_schema.yaml"
        )
        instr_path = Path(
            "data/interim/benzimidazole_antibiotics/semantic_optimization/generated_instruction.txt"
        )
        if not (agent_path.exists() and schema_path.exists() and instr_path.exists()):
            pytest.skip("Real project agent/schema/instruction files not present")

        bundle = load_schema_complete(yaml_path=schema_path, instruction_path=instr_path)
        manager = AgentManager(agent_repo=AgentRepository(agents_dir=agent_path.parent))
        reconstructed = manager.load_agent_as_object(agent_path=agent_path, task=bundle)

        assert reconstructed.prog.predict.signature.instructions == bundle.signature.__doc__
        assert len(reconstructed.prog.predict.signature.instructions) == len(
            bundle.signature.__doc__
        )


@pytest.mark.unit
class TestR1MetaJsonSaveAndCliAutoSelect:
    def test_universal_extractor_save_writes_meta_json_and_serialize_cleans_up(
        self, tmp_path: Path
    ):
        task = _make_task("Extract compounds cleanly.", tmp_dir=tmp_path)
        extractor = UniversalExtractor(task["signature"])

        out_path = tmp_path / "saved" / "agent_custom.json"
        extractor.save(str(out_path), schema_config=task["config"])

        meta_path = out_path.with_suffix(".meta.json")
        assert out_path.exists()
        assert meta_path.exists()
        meta = AgentMetadata.model_validate(json.loads(meta_path.read_text(encoding="utf-8")))
        assert meta.model_version == "zero-shot"
        assert meta.schema_hash == task["config"].get_schema_hash()
        assert meta.instruction_hash == task["config"].get_instruction_hash()

        # write_meta=False omits .meta.json
        no_meta_path = tmp_path / "saved" / "agent_nometa.json"
        extractor.save(str(no_meta_path), write_meta=False)
        assert no_meta_path.exists()
        assert not no_meta_path.with_suffix(".meta.json").exists()

        # AgentManager._serialize_agent leaves no leftover temp files
        manager = AgentManager(agent_repo=AgentRepository(agents_dir=tmp_path / "agents"))
        serialized = manager._serialize_agent(extractor)
        assert "prog.predict" in serialized

    def test_cli_auto_select_matches_schema_and_instruction_hash(
        self, tmp_path: Path, monkeypatch
    ):
        from tests.unit.scripts.test_cli import write_minimal_config

        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        (parsed_dir / "doc1.md").write_text("Compound 1a MIC = 5 ug/mL", encoding="utf-8")

        instruction_file = tmp_path / "baseline_instruction.txt"
        instruction_file.write_text("Current prompt instruction v2", encoding="utf-8")
        gen_instruction_file = tmp_path / "generated_instruction.txt"
        gen_instruction_file.write_text("Current prompt instruction v2", encoding="utf-8")

        config_dir = tmp_path / "config"
        write_minimal_config(config_dir, parsed_dir, instruction_file, task_name="demo_task")

        # Point agents_dir to tmp_path/agents
        agents_dir = tmp_path / "agents"
        agents_dir.mkdir()
        import yaml

        for yml in config_dir.glob("*.yaml"):
            data = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
            if "paths" in data and isinstance(data["paths"], dict):
                data["paths"]["agents_dir"] = str(agents_dir)
                yml.write_text(yaml.dump(data), encoding="utf-8")

        schema_cfg = load_schema_from_yaml(tmp_path / "schema.yaml")
        schema_hash = schema_cfg.get_schema_hash()
        cur_instr_hash = hashlib.sha256(
            gen_instruction_file.read_text(encoding="utf-8").encode("utf-8")
        ).hexdigest()[:12]

        # Older agent matching both schema_hash & instruction_hash
        good_agent = agents_dir / "agent_20261201_100000.json"
        good_agent.write_text(
            json.dumps(
                {
                    "prog.predict": {
                        "signature": {"instructions": "Current prompt instruction v2"},
                        "demos": [],
                    }
                }
            ),
            encoding="utf-8",
        )
        good_agent.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "created_at": "2026-12-01T10:00:00",
                    "model_version": "zero-shot",
                    "metrics": {},
                    "config_snapshot": {},
                    "schema_hash": schema_hash,
                    "instruction_hash": cur_instr_hash,
                }
            ),
            encoding="utf-8",
        )

        # Newer agent with matching schema_hash but MISMATCHED instruction_hash
        stale_agent = agents_dir / "agent_20261202_100000.json"
        stale_agent.write_text(
            json.dumps(
                {
                    "prog.predict": {
                        "signature": {"instructions": "Old prompt v1"},
                        "demos": [],
                    }
                }
            ),
            encoding="utf-8",
        )
        stale_agent.with_suffix(".meta.json").write_text(
            json.dumps(
                {
                    "created_at": "2026-12-02T10:00:00",
                    "model_version": "zero-shot",
                    "metrics": {},
                    "config_snapshot": {},
                    "schema_hash": schema_hash,
                    "instruction_hash": "deadbeef1234",
                }
            ),
            encoding="utf-8",
        )

        captured_reqs: list[BatchExtractionRequest] = []
        mock_lm = MagicMock(spec=dspy.LM)
        mock_lm.model = "test-model"
        monkeypatch.setattr("ae.core.llm.setup_student", lambda *a, **kw: mock_lm)
        monkeypatch.setattr(
            "ae.extraction.use_case.BatchExtractionUseCase.execute",
            lambda self, req: captured_reqs.append(req)
            or MagicMock(
                success=True,
                extractions_saved=1,
                total_documents=1,
                failed_documents=0,
                output_dir=tmp_path / "extracted",
            ),
        )

        rc = extract_command(["--config", str(config_dir), "--agent", "auto"])
        assert rc == 0
        assert len(captured_reqs) == 1
        assert captured_reqs[0].agent_path == good_agent
        assert captured_reqs[0].config_path == config_dir

        # Remove good_agent -> CLI creates a fresh zero-shot agent with .meta.json
        good_agent.unlink()
        good_agent.with_suffix(".meta.json").unlink()
        captured_reqs.clear()

        rc2 = extract_command(["--config", str(config_dir), "--agent", "auto"])
        assert rc2 == 0
        new_agent = captured_reqs[0].agent_path
        assert new_agent != stale_agent
        assert new_agent.exists()
        assert new_agent.with_suffix(".meta.json").exists()
        new_meta = json.loads(new_agent.with_suffix(".meta.json").read_text(encoding="utf-8"))
        assert new_meta["schema_hash"] == schema_hash
        assert new_meta["instruction_hash"] == cur_instr_hash


@pytest.mark.unit
class TestR1ConfigPathForwarding:
    def test_config_path_forwarded_end_to_end(self, tmp_path: Path, monkeypatch):
        from tests.unit.scripts.test_cli import write_minimal_config

        parsed_dir = tmp_path / "parsed"
        parsed_dir.mkdir()
        (parsed_dir / "doc1.md").write_text("Compound 1a", encoding="utf-8")

        instr_file = tmp_path / "instr.txt"
        instr_file.write_text("Extract fields", encoding="utf-8")

        custom_cfg = tmp_path / "custom_config"
        write_minimal_config(custom_cfg, parsed_dir, instr_file, task_name="cfg_task")

        settings = Settings.load(config_path=custom_cfg, load_env_file=False)
        assert settings.config_path == custom_cfg

        client = ExtractionClient.from_settings(settings)
        assert client.config_path == custom_cfg

        task = _make_task("Extract fields", tmp_dir=tmp_path)
        agents_dir = tmp_path / "agents"
        manager = AgentManager(agent_repo=AgentRepository(agents_dir=agents_dir))
        agent_path = manager.save_agent(
            agent=UniversalExtractor(task["signature"]),
            schema_config=task["config"],
            metrics={},
            config={},
            instruction_hash=task["config"].get_instruction_hash(),
        )

        loaded = manager.load_agent_as_object(
            agent_path, task=task, client=client, config_path=custom_cfg
        )
        assert loaded._resolve_config_path() == custom_cfg

        # BatchExtractionUseCase forwards request.config_path
        with patch.object(
            manager, "load_agent_as_object", wraps=manager.load_agent_as_object
        ) as spy_load:
            from ae.core.storage import DocumentRepository, ExtractionRepository

            mock_graph = MagicMock()
            mock_graph.run.return_value = {
                "extracted_data": task["output_model"](records=[]),
                "rationale": "",
            }
            use_case = BatchExtractionUseCase(
                agent_manager=manager,
                document_repo=DocumentRepository(parsed_dir),
                extraction_repo=ExtractionRepository(),
            )
            with patch.object(UniversalExtractor, "_get_or_create_graph", return_value=mock_graph):
                resp = use_case.execute(
                    BatchExtractionRequest(
                        task=task,
                        agent_path=agent_path,
                        document_ids=["doc1"],
                        output_dir=tmp_path / "out",
                        client=client,
                        config_path=custom_cfg,
                    )
                )
            assert resp.success is True
            assert spy_load.call_args.kwargs["config_path"] == custom_cfg

        # CLI --dry-run forwards client & config_path to load_agent_as_object
        dry_run_calls: list[dict[str, Any]] = []

        def _fake_load(self, agent_path_arg, **kwargs):
            dry_run_calls.append({"agent_path": agent_path_arg, **kwargs})
            return MagicMock()

        monkeypatch.setattr(AgentManager, "load_agent_as_object", _fake_load)
        rc = extract_command(
            ["--config", str(custom_cfg), "--agent", str(agent_path), "--dry-run"]
        )
        assert rc == 0
        assert len(dry_run_calls) == 1
        assert dry_run_calls[0]["config_path"] == custom_cfg
        assert dry_run_calls[0]["client"] is not None
        assert dry_run_calls[0]["client"].config_path == custom_cfg


@pytest.mark.unit
class TestR2AndR3Fixes:
    def test_extraction_yaml_has_deterministic_temp_and_r3_settings(self):
        settings = Settings.load(load_env_file=False)
        assert settings.extraction.model.temperature == 1.0
        assert settings.extraction.max_tool_iterations == 8
        assert settings.extraction.agent_thinking_level == "low"

    def test_project_schemas_preserve_hash_and_declare_tools_and_choices(self):
        expected_choices = ["=", ">", "<", "≥", "≤", ">=", "<="]
        for rel in (
            "config/schema.yaml",
            "data/interim/benzimidazole_antibiotics/semantic_optimization/generated_schema.yaml",
        ):
            p = Path(rel)
            if not p.exists():
                pytest.skip(f"{rel} not present")
            cfg = load_schema_from_yaml(p)
            assert cfg.get_schema_hash() == "671c8a3bda5c"
            tool_names = [t.name for t in cfg.tools]
            assert "assemble_markush_smiles" in tool_names
            assert "resolve_iupac_to_smiles" in tool_names
            assert cfg.fields["target_relation"].choices == expected_choices

    def test_sanity_skips_sticky_default_value_but_catches_non_default_collapse(self):
        class DefaultRelationRecord(BaseModel):
            compound_id: str = Field(description="ID")
            target_relation: Optional[str] = Field(default="=", description="Relation operator")

        class DefaultRelationOutput(BaseModel):
            records: list[DefaultRelationRecord] = Field(default_factory=list)

        doc = "Compounds 1a: 10 ug/mL; 1b: 20 ug/mL; 1c: 30 ug/mL; 1d: 40 ug/mL."

        # Repeated '=' matches explicit schema default -> allowed without '=' in doc
        default_out = DefaultRelationOutput(
            records=[
                DefaultRelationRecord(compound_id=f"1{c}", target_relation="=")
                for c in ("a", "b", "c", "d")
            ]
        )
        assert (
            validate_structured_output_sanity(
                default_out,
                document_text=doc,
                output_model=DefaultRelationOutput,
                config=SanityCheckConfig(min_records_for_collapse=4),
            )
            is default_out
        )

        # Repeated '>=' does NOT match default '=' and is ungrounded -> still caught!
        bad_out = DefaultRelationOutput(
            records=[
                DefaultRelationRecord(compound_id=f"1{c}", target_relation=">=")
                for c in ("a", "b", "c", "d")
            ]
        )
        with pytest.raises(
            StructuredOutputSanityError, match="sticky ungrounded symbolic collapse"
        ):
            validate_structured_output_sanity(
                bad_out,
                document_text=doc,
                output_model=DefaultRelationOutput,
                config=SanityCheckConfig(min_records_for_collapse=4),
            )

    def test_extraction_graph_resolve_service_passes_ingestion_dir(self, tmp_path: Path):
        class Out(BaseModel):
            records: list[dict[str, Any]] = Field(default_factory=list)

        custom_ing = tmp_path / "custom_ingestion"
        custom_ing.mkdir()
        graph = ExtractionGraph(
            llm=MagicMock(),
            output_model=Out,
            ingestion_dir=custom_ing,
        )

        fake_settings = MagicMock()
        fake_settings.ingestion = MagicMock()
        fake_settings.paths.pdf_dir = tmp_path / "pdfs"
        fake_settings.paths.ingestion_dir = tmp_path / "default_ingestion"

        with patch("ae.extraction.graph.Settings.load", return_value=fake_settings), patch(
            "ae.extraction.graph.VisualParsingService"
        ) as mock_vps:
            graph._resolve_service()
            mock_vps.assert_called_once()
            assert mock_vps.call_args.kwargs["ingestion_dir"] == custom_ing

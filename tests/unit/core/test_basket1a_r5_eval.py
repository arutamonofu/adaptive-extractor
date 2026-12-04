# mypy: ignore-errors

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import dspy
import pandas as pd
import pytest

from ae.core.evaluation.gt_sync import sync_interim_gt_splits
from ae.core.evaluation.metrics import TaskMetric
from ae.core.evaluation.runner import (
    evaluate_extractions,
    format_dual_report_markdown,
)
from ae.core.evaluation.runner import (
    main as evaluate_main,
)


def _write_csv(path: Path, columns: list[str], rows: list[list[str]]) -> None:
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(path, index=False)


@pytest.mark.unit
class TestGTSync:
    """Tests for domain-neutral train/val-only GT synchronization."""

    def test_sync_interim_gt_splits_updates_train_val_and_preserves_test_verbatim(
        self, tmp_path: Path
    ) -> None:
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps(
                {
                    "train": ["Doc_Train_1"],
                    "val": ["doc_val_1"],
                    "test": ["doc_test_1"],
                }
            ),
            encoding="utf-8",
        )

        cols = ["pdf", "compound_id", "target_value"]
        raw_gt = tmp_path / "raw_gt.csv"
        interim_gt = tmp_path / "interim_gt.csv"

        _write_csv(
            raw_gt,
            cols,
            [
                ["doc_train_1", "1a", "12.50"],
                ["doc_train_1", "1b", "6.25"],
                ["doc_val_1", "2a", "4.0"],
                ["doc_test_1", "9a", "99.9"],  # Post-audit edit that must NOT leak
                ["doc_other_1", "7a", "1.0"],
            ],
        )
        _write_csv(
            interim_gt,
            cols,
            [
                ["doc_train_1", "1a", "12.5"],  # Stale train value
                ["doc_test_1", "9a", "21.10"],  # Pre-audit test row (preserve trailing 0)
                ["doc_test_1", "9b", "8.0"],  # Extra pre-audit test row
                ["doc_val_1", "2a", "5.0"],  # Stale val value
                ["doc_other_1", "7a", "1.0"],
            ],
        )

        result = sync_interim_gt_splits(raw_gt, interim_gt, splits_path)
        assert result["updated"] is True
        assert result["updated_doc_ids"] == ["doc_train_1", "doc_val_1"]
        assert result["test_rows_count"] == 2
        assert result["preserved_rows_by_split"]["test"] == 2
        assert result["preserved_rows_by_split"]["other"] == 1

        synced_df = pd.read_csv(interim_gt, dtype=str, keep_default_na=False)
        train_rows = synced_df[synced_df["pdf"] == "doc_train_1"].to_dict(orient="records")
        assert train_rows == [
            {"pdf": "doc_train_1", "compound_id": "1a", "target_value": "12.50"},
            {"pdf": "doc_train_1", "compound_id": "1b", "target_value": "6.25"},
        ]
        val_rows = synced_df[synced_df["pdf"] == "doc_val_1"].to_dict(orient="records")
        assert val_rows == [
            {"pdf": "doc_val_1", "compound_id": "2a", "target_value": "4.0"}
        ]
        test_rows = synced_df[synced_df["pdf"] == "doc_test_1"].to_dict(orient="records")
        assert test_rows == [
            {"pdf": "doc_test_1", "compound_id": "9a", "target_value": "21.10"},
            {"pdf": "doc_test_1", "compound_id": "9b", "target_value": "8.0"},
        ]

        # Re-running is a no-op and keeps exact bytes unchanged
        before_bytes = interim_gt.read_bytes()
        result2 = sync_interim_gt_splits(raw_gt, interim_gt, splits_path)
        assert result2["updated"] is False
        assert result2["updated_doc_ids"] == []
        assert result2["test_rows_sha256"] == result["test_rows_sha256"]
        assert interim_gt.read_bytes() == before_bytes

    def test_sync_interim_gt_splits_domain_neutral_id_column_and_new_train_doc(
        self, tmp_path: Path
    ) -> None:
        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps({"train": ["study_a", "study_b"], "test": ["study_t"]}),
            encoding="utf-8",
        )
        cols = ["filename", "metric", "value"]
        raw_gt = tmp_path / "raw.csv"
        interim_gt = tmp_path / "interim.csv"

        _write_csv(
            raw_gt,
            cols,
            [
                ["study_a.pdf", "IC50", "1.5"],
                ["study_b.pdf", "IC50", "3.0"],
                ["study_t.pdf", "IC50", "999"],
            ],
        )
        _write_csv(
            interim_gt,
            cols,
            [
                ["study_a.pdf", "IC50", "1.5"],
                ["study_t.pdf", "IC50", "2.0"],
            ],
        )

        result = sync_interim_gt_splits(raw_gt, interim_gt, splits_path)
        assert result["updated"] is True
        assert result["updated_doc_ids"] == ["study_b"]
        assert result["test_rows_count"] == 1

        df = pd.read_csv(interim_gt, dtype=str, keep_default_na=False)
        assert list(df["filename"]) == ["study_a.pdf", "study_b.pdf", "study_t.pdf"]
        assert df.loc[df["filename"] == "study_t.pdf", "value"].iloc[0] == "2.0"


@pytest.mark.unit
class TestTaskMetricAndValJudgeCounters:
    """Tests for TaskMetric forwarding/logging and SemanticOptimizationGraph judge counters."""

    def test_task_metric_forwards_batch_size_and_alignment_cutoff(self) -> None:
        calls = []

        class BatchSpyLLM:
            def __call__(self, messages, **kwargs):
                calls.append(messages)
                return ['{"0": {"name": {"match": "YES"}}, "1": {"name": {"match": "YES"}}}']

        metric = TaskMetric(
            task_config={"name": "assay", "compare_fields": ["id", "name"]},
            float_tolerance=0.05,
            student_llm=BatchSpyLLM(),
            enable_semantic_judge=True,
            max_judge_batch_size=2,
            min_alignment_score=0.4,
        )
        assert metric.matcher.max_judge_batch_size == 2
        assert metric.matcher.min_alignment_score == pytest.approx(0.4)

        # With cutoff=0.4 and 1 of 2 fields matching (combined=0.5 >= 0.4), pairs stay matched;
        # batch size=2 groups both pairs into 1 LLM call.
        ex = dspy.Example(
            extracted_data={
                "records": [
                    {"id": "1", "name": "Staphylococcus aureus"},
                    {"id": "2", "name": "Escherichia coli"},
                ]
            }
        )
        pred = dspy.Prediction(
            extracted_data={
                "records": [
                    {"id": "1", "name": "S. aureus"},
                    {"id": "2", "name": "E. coli"},
                ]
            }
        )
        score = metric(ex, pred)
        assert isinstance(score, float)
        assert score == pytest.approx(1.0)
        assert len(calls) == 1
        assert '=== PAIR "0" ===' in calls[0][1]["content"]
        assert '=== PAIR "1" ===' in calls[0][1]["content"]

    def test_task_metric_log_metrics_records_strict_f1_and_judge_counters(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class BrokenJudgeLLM:
            def __call__(self, messages, **kwargs):
                return ["not valid json at all"]

        metric = TaskMetric(
            task_config={"name": "assay", "compare_fields": ["id", "organism"]},
            float_tolerance=0.05,
            student_llm=BrokenJudgeLLM(),
            enable_semantic_judge=True,
        )
        ex = dspy.Example(
            extracted_data={"records": [{"id": "1", "organism": "Staphylococcus aureus"}]}
        )
        pred = dspy.Prediction(
            extracted_data={"records": [{"id": "1", "organism": "S. aureus"}]}
        )
        with caplog.at_level(logging.INFO, logger="ae.core.evaluation.metrics"):
            score = metric(ex, pred)

        assert isinstance(score, float)
        assert score == pytest.approx(0.5)
        log_text = "\n".join(rec.message for rec in caplog.records)
        assert "Strict F1" in log_text
        assert "Judge Parse Failures" in log_text
        assert "Judge API Errors" in log_text

        # Backward-compatibility with minimal mock report missing strict/judge keys
        metric._log_metrics(
            {
                "f1": 0.8,
                "precision": 0.8,
                "recall": 0.8,
                "counts": {"preds": 1, "gts": 1},
                "fields": {"id": 1.0},
            }
        )

    def test_evaluate_prompt_on_val_preserves_and_sums_judge_counters(
        self, tmp_path: Path
    ) -> None:
        from ae.semantic_optimization.context import RunContext
        from ae.semantic_optimization.graph import SemanticOptimizationGraph

        schema_path = tmp_path / "schema.yaml"
        schema_path.write_text(
            "name: test\n"
            "float_tolerance: 0.05\n"
            "fields:\n"
            "  compound_id:\n"
            "    type: str\n"
            "  bacteria:\n"
            "    type: str\n"
            "compare_fields:\n"
            "  - compound_id\n"
            "  - bacteria\n",
            encoding="utf-8",
        )
        gen_prompt = tmp_path / "generated_instruction.txt"
        gen_prompt.write_text("Prompt", encoding="utf-8")

        gt_path = tmp_path / "gt.csv"
        gt_path.write_text(
            "pdf,compound_id,bacteria\n"
            "val_1,1a,S. aureus\n"
            "val_2,2a,E. coli\n",
            encoding="utf-8",
        )
        ingest_dir = tmp_path / "ingest"
        ingest_dir.mkdir(parents=True, exist_ok=True)
        (ingest_dir / "val_1.md").write_text("Doc 1", encoding="utf-8")
        (ingest_dir / "val_2.md").write_text("Doc 2", encoding="utf-8")

        ctx = MagicMock(spec=RunContext)
        ctx.schema_path = schema_path
        ctx.generated_schema_path = None
        ctx.generated_prompt_path = gen_prompt
        ctx.active_gt_path = gt_path
        ctx.ingestion_dir = ingest_dir
        ctx.config_path = None
        ctx.re_client = MagicMock()
        mock_extractor = MagicMock()
        mock_extractor.forward.return_value = MagicMock(extracted_data={"records": []})
        ctx.re_client.create_validation_extractor.return_value = mock_extractor

        mock_matcher = MagicMock()
        mock_matcher.fields = ["compound_id", "bacteria"]
        mock_matcher.get_detailed_report.side_effect = [
            {
                "f1": 0.9,
                "strict_f1": 0.7,
                "counts": {"preds": 1, "gts": 1},
                "fields": {"compound_id": 1.0, "bacteria": 0.8},
                "strict_fields": {"compound_id": 1.0, "bacteria": 0.4},
                "field_correct": {"compound_id": 1, "bacteria": 1},
                "field_total": {"compound_id": 1, "bacteria": 1},
                "strict_field_correct": {"compound_id": 1, "bacteria": 0},
                "strict_field_total": {"compound_id": 1, "bacteria": 1},
                "judge_parse_failures": 2,
                "judge_api_errors": 1,
            },
            {
                "f1": 0.5,
                "strict_f1": 0.5,
                "counts": {"preds": 1, "gts": 1},
                "fields": {"compound_id": 1.0, "bacteria": 0.0},
                "strict_fields": {"compound_id": 1.0, "bacteria": 0.0},
                "field_correct": {"compound_id": 1, "bacteria": 0},
                "field_total": {"compound_id": 1, "bacteria": 1},
                "strict_field_correct": {"compound_id": 1, "bacteria": 0},
                "strict_field_total": {"compound_id": 1, "bacteria": 1},
                "judge_parse_failures": 1,
                "judge_api_errors": 3,
            },
        ]
        mock_metric = MagicMock()
        mock_metric.matcher = mock_matcher
        mock_metric._extract_records.return_value = []

        graph = SemanticOptimizationGraph(
            context=ctx, train_doc_ids=[], val_doc_ids=["val_1", "val_2"]
        )
        with patch("ae.core.evaluation.TaskMetric", return_value=mock_metric):
            out = graph._evaluate_prompt_on_val(
                ctx=ctx,
                val_ids=["val_1", "val_2"],
                eval_schema_path=schema_path,
                generated_path=gen_prompt,
                selection_metric="micro_f1",
                enable_judge=True,
            )

        assert out["judge_parse_failures"] == 3
        assert out["judge_api_errors"] == 4
        assert out["doc_scores"]["val_1"]["judge_parse_failures"] == 2
        assert out["doc_scores"]["val_1"]["judge_api_errors"] == 1
        assert out["doc_scores"]["val_2"]["judge_parse_failures"] == 1
        assert out["doc_scores"]["val_2"]["judge_api_errors"] == 3


@pytest.mark.unit
class TestDualReportingEvaluationRunner:
    """Tests for systemic dual-reporting evaluation runner and ae-evaluate CLI."""

    def _build_fixture_workspace(self, tmp_path: Path) -> dict[str, Path]:
        schema_path = tmp_path / "schema.yaml"
        schema_path.write_text(
            "name: bioassay_test\n"
            "float_tolerance: 0.05\n"
            "fields:\n"
            "  compound_id:\n"
            "    type: str\n"
            "    required: false\n"
            "  organism:\n"
            "    type: str\n"
            "    required: false\n"
            "  value:\n"
            "    type: str\n"
            "    required: false\n"
            "compare_fields:\n"
            "  - compound_id\n"
            "  - organism\n"
            "  - value\n",
            encoding="utf-8",
        )

        splits_path = tmp_path / "splits.json"
        splits_path.write_text(
            json.dumps(
                {
                    "train": ["train_1"],
                    "test": ["Doc_Canary_1", "doc_canary_2", "doc_non_1", "doc_non_2"],
                }
            ),
            encoding="utf-8",
        )

        extracted_dir = tmp_path / "extracted"
        extracted_dir.mkdir(parents=True, exist_ok=True)
        preds_by_doc = {
            "doc_canary_1": [
                {"compound_id": "1a", "organism": "S. a.", "value": "8"},
            ],
            "doc_canary_2": [
                {"compound_id": "2a", "organism": "E. coli", "value": "16"},
            ],
            "doc_non_1": [
                {"compound_id": "3a", "organism": "B. subtilis", "value": "4"},
            ],
            "doc_non_2": [
                {"compound_id": "4a", "organism": "P. aeruginosa", "value": "32"},
            ],
        }
        for doc_id, recs in preds_by_doc.items():
            (extracted_dir / f"{doc_id}.json").write_text(
                json.dumps({"extraction": {"records": recs}}),
                encoding="utf-8",
            )

        cols = ["pdf", "compound_id", "organism", "value"]
        pre_audit_gt = tmp_path / "pre_audit.csv"
        post_audit_gt = tmp_path / "post_audit.csv"

        _write_csv(
            pre_audit_gt,
            cols,
            [
                ["doc_canary_1", "1a", "Staphylococcus aureus", "8"],
                ["doc_canary_2", "2a", "E. coli", "16"],
                ["doc_non_1", "3a", "B. subtilis", "4"],
                ["doc_non_2", "4a", "P. aeruginosa", "32"],
            ],
        )
        # post_audit adds one missed GT row in doc_non_2 and edits doc_canary_1 value
        _write_csv(
            post_audit_gt,
            cols,
            [
                ["doc_canary_1", "1a", "Staphylococcus aureus", "8"],
                ["doc_canary_2", "2a", "E. coli", "16"],
                ["doc_non_1", "3a", "B. subtilis", "4"],
                ["doc_non_2", "4a", "P. aeruginosa", "32"],
                ["doc_non_2", "4b", "E. coli", "64"],
            ],
        )

        instruction_path = tmp_path / "instruction.txt"
        instruction_path.write_text("Test instruction", encoding="utf-8")
        agent_path = tmp_path / "agent.json"
        agent_path.write_text('{"state": "ok"}', encoding="utf-8")

        return {
            "schema": schema_path,
            "splits": splits_path,
            "extracted": extracted_dir,
            "pre_audit": pre_audit_gt,
            "post_audit": post_audit_gt,
            "instruction": instruction_path,
            "agent": agent_path,
        }

    def test_evaluate_extractions_dual_reporting_variants_and_slices(
        self, tmp_path: Path
    ) -> None:
        paths = self._build_fixture_workspace(tmp_path)

        class StubJudgeLLM:
            model = "stub-judge-v1"

            def __call__(self, messages, **kwargs):
                user_text = messages[1]["content"]
                if "Staphylococcus aureus" in user_text:
                    return [
                        '{"organism": {"reasoning": "abbreviation", "match": "YES"}}'
                    ]
                return ['{"organism": {"match": "NO"}}']

        out_json = tmp_path / "reports" / "eval.json"
        out_md = tmp_path / "reports" / "eval.md"

        report = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={
                "pre_audit": paths["pre_audit"],
                "post_audit": paths["post_audit"],
            },
            split="test",
            slices={
                "canary_contacted": ["DOC_CANARY_1.pdf", "doc_canary_2"],
                "non_canary": ["doc_non_1", "DOC_NON_2"],
            },
            student_llm=StubJudgeLLM(),
            enable_semantic_judge=True,
            require_cache_disabled=True,
            enable_cache=False,
            instruction_path=paths["instruction"],
            agent_path=paths["agent"],
            output_json=out_json,
            output_markdown=out_md,
        )

        # Provenance & SHA256 digests
        prov = report["provenance"]
        assert prov["enable_cache"] is False
        assert prov["require_cache_disabled"] is True
        assert prov["judge_model"] == "stub-judge-v1"
        assert len(prov["schema_hash"]) == 12
        assert prov["sha256"]["schema"]
        assert prov["sha256"]["splits"]
        assert prov["sha256"]["instruction"]
        assert prov["sha256"]["agent"]
        assert set(prov["sha256"]["gt_variants"].keys()) == {"pre_audit", "post_audit"}

        # Pre-audit vs Post-audit dual reporting
        pre = report["variants"]["pre_audit"]
        post = report["variants"]["post_audit"]

        # doc_canary_1 has strict F1 = 2/3 (organism differs strictly), semantic F1 = 1.0
        assert pre["per_doc"]["doc_canary_1"]["strict_f1"] == pytest.approx(2.0 / 3.0)
        assert pre["per_doc"]["doc_canary_1"]["semantic_f1"] == pytest.approx(1.0)
        assert pre["overall"]["semantic_macro_f1"] == pytest.approx(1.0)
        assert pre["overall"]["semantic_micro_f1"] == pytest.approx(1.0)
        assert pre["overall"]["strict_macro_f1"] < pre["overall"]["semantic_macro_f1"]
        assert pre["overall"]["judge_parse_failures"] == 0
        assert pre["overall"]["judge_api_errors"] == 0

        # Post-audit adds 1 missed row in doc_non_2 -> lowers non_canary and overall F1
        assert post["overall"]["total_gts"] == 5
        assert post["overall"]["semantic_micro_f1"] < pre["overall"]["semantic_micro_f1"]
        assert post["slices"]["canary_contacted"]["doc_count"] == 2
        assert post["slices"]["non_canary"]["doc_count"] == 2
        assert post["slices"]["canary_contacted"]["semantic_macro_f1"] == pytest.approx(1.0)
        assert post["slices"]["non_canary"]["semantic_macro_f1"] < 1.0
        assert "per_field_f1" in post["overall"]
        assert "strict_per_field_f1" in post["overall"]

        # Files written & valid
        assert out_json.exists()
        assert out_md.exists()
        parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
        assert parsed_json["variants"]["pre_audit"]["overall"]["semantic_macro_f1"] == (
            pytest.approx(1.0)
        )
        md_text = out_md.read_text(encoding="utf-8")
        assert "pre_audit" in md_text
        assert "post_audit" in md_text
        assert "canary_contacted" in md_text
        assert "non_canary" in md_text
        assert format_dual_report_markdown(report) == md_text

    def test_evaluate_extractions_cache_guard_and_judge_counter_propagation(
        self, tmp_path: Path
    ) -> None:
        paths = self._build_fixture_workspace(tmp_path)

        # 1. Explicit enable_cache=True rejected when require_cache_disabled=True
        with pytest.raises(ValueError, match="enable_cache=False"):
            evaluate_extractions(
                extracted_dir=paths["extracted"],
                schema_path=paths["schema"],
                splits_file=paths["splits"],
                gt_variants={"pre_audit": paths["pre_audit"]},
                enable_semantic_judge=False,
                require_cache_disabled=True,
                enable_cache=True,
            )

        # 2. Settings with extraction.enable_cache=True rejected
        bad_settings = SimpleNamespace(extraction=SimpleNamespace(enable_cache=True))
        with pytest.raises(ValueError, match="settings.extraction.enable_cache=False"):
            evaluate_extractions(
                extracted_dir=paths["extracted"],
                schema_path=paths["schema"],
                splits_file=paths["splits"],
                gt_variants={"pre_audit": paths["pre_audit"]},
                enable_semantic_judge=False,
                require_cache_disabled=True,
                settings=bad_settings,  # type: ignore[arg-type]
            )

        # 3. student_llm with enable_cache=True rejected
        with pytest.raises(ValueError, match="student_llm with enable_cache=False"):
            evaluate_extractions(
                extracted_dir=paths["extracted"],
                schema_path=paths["schema"],
                splits_file=paths["splits"],
                gt_variants={"pre_audit": paths["pre_audit"]},
                student_llm=SimpleNamespace(enable_cache=True),
                enable_semantic_judge=True,
                require_cache_disabled=True,
            )

        # 4. Judge parse failure & API error propagation in runner
        class FlakyJudgeLLM:
            model = "flaky-judge"

            def __call__(self, messages, **kwargs):
                raise RuntimeError("429 rate limit")

        rep = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={"pre_audit": paths["pre_audit"]},
            student_llm=FlakyJudgeLLM(),
            enable_semantic_judge=True,
            require_cache_disabled=True,
            enable_cache=False,
        )
        assert rep["variants"]["pre_audit"]["overall"]["judge_api_errors"] == 1
        assert rep["variants"]["pre_audit"]["per_doc"]["doc_canary_1"]["judge_api_errors"] == 1

        # 5. require_cache_disabled=False permits enable_cache=True
        rep_cached = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={"pre_audit": paths["pre_audit"]},
            enable_semantic_judge=False,
            require_cache_disabled=False,
            enable_cache=True,
        )
        assert rep_cached["provenance"]["enable_cache"] is True

    def test_evaluate_extractions_constructs_judge_from_settings_with_cache_false(
        self, tmp_path: Path
    ) -> None:
        paths = self._build_fixture_workspace(tmp_path)
        from pydantic import SecretStr

        from ae.core.config.llm_settings import ApiConfig, LLMInstanceConfig

        judge_cfg = LLMInstanceConfig(
            provider="api",
            model="openai/gpt-4o-mini",
            timeout=60,
            max_retries=1,
            temperature=0.0,
            rate_limit_delay=0.0,
            top_p=0.95,
            enable_cache=True,  # Runner must force enable_cache=False from frozen guard
            api=ApiConfig(
                api_key=SecretStr("test-key"),
                max_tokens=1024,
                openrouter_cache=True,
            ),
        )
        fake_settings = SimpleNamespace(
            extraction=SimpleNamespace(enable_cache=False),
            llm=SimpleNamespace(semantic_judge=judge_cfg, student=judge_cfg),
            circuit_breaker=None,
        )

        captured_create_lm_kwargs = {}
        captured_cfg = {}

        class FakeLM:
            model = "openai/gpt-4o-mini"

            def __call__(self, prompt=None, **kwargs):
                return ['{"organism": {"reasoning": "abbr", "match": "YES"}}']

        def _fake_create_lm(cfg, **kwargs):
            captured_cfg["cfg"] = cfg
            captured_create_lm_kwargs.update(kwargs)
            return FakeLM()

        with patch("ae.core.llm.provider.create_lm", side_effect=_fake_create_lm):
            rep = evaluate_extractions(
                extracted_dir=paths["extracted"],
                schema_path=paths["schema"],
                splits_file=paths["splits"],
                gt_variants={"pre_audit": paths["pre_audit"]},
                enable_semantic_judge=True,
                require_cache_disabled=True,
                settings=fake_settings,  # type: ignore[arg-type]
            )

        assert captured_create_lm_kwargs["enable_cache"] is False
        assert captured_cfg["cfg"] is not judge_cfg
        assert captured_cfg["cfg"].enable_cache is False
        assert captured_cfg["cfg"].api is not None
        assert captured_cfg["cfg"].api.openrouter_cache is False
        assert judge_cfg.enable_cache is True
        assert judge_cfg.api is not None and judge_cfg.api.openrouter_cache is True
        assert rep["provenance"]["enable_cache"] is False
        assert rep["variants"]["pre_audit"]["overall"]["semantic_macro_f1"] == pytest.approx(1.0)

    def test_ae_evaluate_cli_main_offline(self, tmp_path: Path) -> None:
        paths = self._build_fixture_workspace(tmp_path)
        out_json = tmp_path / "cli_out.json"
        out_md = tmp_path / "cli_out.md"

        rc = evaluate_main(
            [
                "--extracted-dir",
                str(paths["extracted"]),
                "--schema",
                str(paths["schema"]),
                "--splits-file",
                str(paths["splits"]),
                "--split",
                "test",
                "--gt-variant",
                f"pre_audit={paths['pre_audit']}",
                "--gt-variant",
                f"post_audit={paths['post_audit']}",
                "--slice",
                "canary_contacted=doc_canary_1,doc_canary_2",
                "--slice",
                "non_canary=doc_non_1,doc_non_2",
                "--no-semantic-judge",
                "--output-json",
                str(out_json),
                "--output-markdown",
                str(out_md),
            ]
        )
        assert rc == 0
        assert out_json.exists()
        assert out_md.exists()
        data = json.loads(out_json.read_text(encoding="utf-8"))
        assert data["provenance"]["enable_cache"] is False
        assert set(data["variants"].keys()) == {"pre_audit", "post_audit"}

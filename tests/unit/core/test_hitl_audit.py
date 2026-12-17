"""Tests for the Strict -> LLM Judge -> Selective HITL audit cascade."""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from ae.core.evaluation.hitl_audit import (
    apply_audit_verdicts,
    build_blind_audit_queue,
    load_audit_verdicts_and_keys,
    run_interactive_blind_audit,
    save_blind_audit_queue,
)
from ae.core.evaluation.runner import (
    evaluate_extractions,
    format_dual_report_markdown,
)
from ae.core.evaluation.runner import (
    main as evaluate_main,
)


def _write_csv(path: Path, columns: List[str], rows: List[List[str]]) -> None:
    pd.DataFrame(rows, columns=columns).to_csv(path, index=False)


def _pair(
    *,
    status: str = "tp",
    pred: Any = None,
    gold: Any = None,
    mismatched: Dict[str, Any] | None = None,
    soft_fields: List[str] | None = None,
    soft_details: Dict[str, Any] | None = None,
    pred_index: int | None = 0,
    gt_index: int | None = 0,
) -> Dict[str, Any]:
    return {
        "status": status,
        "pred_index": pred_index,
        "gt_index": gt_index,
        "pred": pred,
        "gold": gold,
        "matched_fields": [],
        "strict_matched_fields": [],
        "soft_matched_fields": list(soft_fields or []),
        "soft_match_details": dict(soft_details or {}),
        "mismatched_fields": dict(mismatched or {}),
        "judge_reasoning": {},
        "diagnostic_tag": None,
    }


def _report() -> Dict[str, Any]:
    """Synthetic report: 1 matched (judge NO), 1 matched (judge YES), 1 fp row, 1 fn row."""
    judge_no_pair = _pair(
        status="field_mismatch",
        pred={"organism": "E. coli"},
        gold={"organism": "B. subtilis"},
        mismatched={
            "organism": {
                "reason": "value_mismatch",
                "pred": "E. coli",
                "gold": "B. subtilis",
            }
        },
        pred_index=0,
        gt_index=0,
    )
    judge_yes_pair = _pair(
        status="tp",
        pred={"organism": "S. a."},
        gold={"organism": "Staphylococcus aureus"},
        soft_fields=["organism"],
        soft_details={
            "organism": {
                "method": "semantic_judge",
                "pred": "S. a.",
                "gold": "Staphylococcus aureus",
            }
        },
        pred_index=1,
        gt_index=1,
    )
    fp_pair = _pair(status="fp", pred={"organism": "P. aeruginosa"}, gold=None, pred_index=2)
    fn_pair = _pair(status="fn", pred=None, gold={"organism": "K. pneumoniae"}, gt_index=2)

    return {
        "provenance": {"timestamp_utc": "2026-12-09T00:00:00Z"},
        "split": "test",
        "doc_ids": ["doc_1"],
        "slices": {},
        "variants": {
            "post_audit": {
                "overall": {
                    "doc_ids": ["doc_1"],
                    "doc_count": 1,
                    "total_gts": 3,
                    "total_preds": 3,
                    "semantic_micro_f1": 0.5,
                    "semantic_macro_f1": 0.5,
                    "strict_micro_f1": 0.0,
                    "strict_macro_f1": 0.0,
                    "per_field_f1": {"organism": 0.5},
                    "strict_per_field_f1": {"organism": 0.0},
                },
                "slices": {},
                "per_doc": {
                    "doc_1": {
                        "semantic_f1": 0.5,
                        "semantic_precision": 0.5,
                        "semantic_recall": 0.5,
                        "strict_f1": 0.0,
                        "strict_precision": 0.0,
                        "strict_recall": 0.0,
                        "gts": 3,
                        "preds": 3,
                        "tp": 1,
                        "fp": 1,
                        "fn": 1,
                        "fields": {"organism": 0.5},
                        "strict_fields": {"organism": 0.0},
                        "field_correct": {"organism": 1},
                        "field_total": {"organism": 3},
                        "strict_field_correct": {"organism": 0},
                        "strict_field_total": {"organism": 3},
                        "judge_parse_failures": 0,
                        "judge_api_errors": 0,
                        "diagnostics": {},
                        "pair_results": [
                            judge_no_pair,
                            judge_yes_pair,
                            fp_pair,
                            fn_pair,
                        ],
                    }
                },
            }
        },
    }


@pytest.mark.unit
class TestBuildBlindAuditQueue:
    """Queue construction: buckets, blinding and sampling."""

    def test_buckets_and_defaults(self) -> None:
        queue = build_blind_audit_queue(_report())
        stats = queue["stats"]
        assert stats["judge_no_count"] == 1
        assert stats["judge_yes_soft_total"] == 1
        assert stats["judge_yes_soft_sampled"] == 1
        assert stats["unmatched_row_count"] == 0
        assert stats["total_items"] == 2
        buckets = sorted(locator["bucket"] for locator in queue["key_map"].values())
        assert buckets == ["judge_no", "judge_yes_soft"]

    def test_items_are_blinded(self) -> None:
        queue = build_blind_audit_queue(_report())
        assert queue["items"], "expected a non-empty queue"
        forbidden = {
            "variant",
            "doc_id",
            "bucket",
            "status",
            "reason",
            "method",
            "pair_pos",
            "gt_index",
            "pred_index",
            "judge_reasoning",
        }
        for item in queue["items"]:
            assert not (forbidden & set(item.keys()))
            assert set(item.keys()) == {
                "audit_id",
                "field",
                "pred_value",
                "gold_value",
                "pred_row_context",
                "gold_row_context",
                "verdict",
                "note",
            }
            assert item["verdict"] is None
            # Model/method must never leak into the reviewer payload
            serialized = json.dumps(item, ensure_ascii=False)
            assert "semantic_judge" not in serialized
            assert "judge_yes_soft" not in serialized
            assert "judge_no" not in serialized

    def test_deterministic_soft_matches_are_excluded(self) -> None:
        report = _report()
        pair = report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"][1]
        pair["soft_match_details"]["organism"]["method"] = "numeric_quantity"
        queue = build_blind_audit_queue(report)
        assert queue["stats"]["judge_yes_soft_total"] == 0
        assert queue["stats"]["total_items"] == 1

    def test_unmatched_rows_opt_in(self) -> None:
        queue = build_blind_audit_queue(_report(), include_unmatched_rows=True)
        stats = queue["stats"]
        assert stats["unmatched_row_count"] == 2
        assert stats["total_items"] == 4
        reasons = sorted(
            locator["reason"]
            for locator in queue["key_map"].values()
            if locator["bucket"] == "unmatched_row"
        )
        assert reasons == ["unmatched_fn", "unmatched_fp"]

    @pytest.mark.parametrize(
        ("rate", "expected"),
        [(0.0, 0), (1.0, 5)],
    )
    def test_soft_sample_rate_bounds(self, rate: float, expected: int) -> None:
        report = _report()
        soft_pair = report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"][1]
        # Duplicate the soft pair so sampling is observable
        duplicates = []
        for idx in range(4):
            clone = json.loads(json.dumps(soft_pair))
            clone["pred_index"] = 10 + idx
            clone["gt_index"] = 10 + idx
            duplicates.append(clone)
        report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"].extend(duplicates)
        queue = build_blind_audit_queue(report, soft_sample_rate=rate)
        assert queue["stats"]["judge_yes_soft_total"] == 5
        assert queue["stats"]["judge_yes_soft_sampled"] == expected

    def test_soft_sample_rate_partial_is_deterministic(self) -> None:
        report = _report()
        soft_pair = report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"][1]
        duplicates = []
        for idx in range(3):
            clone = json.loads(json.dumps(soft_pair))
            clone["pred_index"] = 10 + idx
            clone["gt_index"] = 10 + idx
            duplicates.append(clone)
        report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"].extend(duplicates)

        first = build_blind_audit_queue(report, soft_sample_rate=0.5)
        second = build_blind_audit_queue(report, soft_sample_rate=0.5)
        assert first["stats"]["judge_yes_soft_sampled"] == 2
        assert [i["pred_value"] for i in first["items"]] == [
            i["pred_value"] for i in second["items"]
        ]

    def test_invalid_sample_rate_rejected(self) -> None:
        with pytest.raises(ValueError, match="soft_sample_rate"):
            build_blind_audit_queue(_report(), soft_sample_rate=1.5)

    def test_missing_pair_results_yields_empty_queue(self) -> None:
        report = _report()
        del report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"]
        queue = build_blind_audit_queue(report)
        assert queue["items"] == []
        assert queue["stats"]["total_items"] == 0


@pytest.mark.unit
class TestAuditPersistence:
    """Queue/verdicts serialization and key-map discovery."""

    def test_save_splits_public_queue_and_key_map(self, tmp_path: Path) -> None:
        queue = build_blind_audit_queue(_report())
        q_path, key_path = save_blind_audit_queue(queue, tmp_path / "audit" / "queue.json")

        assert q_path.exists() and key_path.exists()
        assert key_path.name == "queue.key.json"

        public = json.loads(q_path.read_text(encoding="utf-8"))
        assert set(public.keys()) == {"schema_version", "items"}
        assert "key_map" not in public

        key_data = json.loads(key_path.read_text(encoding="utf-8"))
        assert key_data["key_map"]
        assert key_data["stats"]["total_items"] == len(public["items"])

    def test_load_discovers_companion_key_file(self, tmp_path: Path) -> None:
        queue = build_blind_audit_queue(_report())
        q_path, _ = save_blind_audit_queue(queue, tmp_path / "queue.json")

        raw, key_map = load_audit_verdicts_and_keys(q_path)
        assert isinstance(raw, dict)
        assert key_map is not None
        assert set(key_map.keys()) == {item["audit_id"] for item in raw["items"]}

    def test_load_prefers_embedded_key_map(self, tmp_path: Path) -> None:
        queue = build_blind_audit_queue(_report())
        embedded = tmp_path / "verdicts.json"
        embedded.write_text(
            json.dumps(
                {"schema_version": 1, "items": queue["items"], "key_map": queue["key_map"]}
            ),
            encoding="utf-8",
        )
        raw, key_map = load_audit_verdicts_and_keys(embedded)
        assert key_map == queue["key_map"]
        assert raw["items"]


@pytest.mark.unit
class TestApplyAuditVerdicts:
    """Human verdicts must move tp/fp/fn and recompute Audited F1."""

    def _verdicts(
        self, queue: Dict[str, Any], mapping: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        items = []
        for item in queue["items"]:
            verdict = mapping.get(queue["key_map"][item["audit_id"]]["bucket"])
            clone = dict(item)
            clone["verdict"] = verdict
            items.append(clone)
        return items

    def test_judge_no_flip_to_yes_adds_tp(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        updated = apply_audit_verdicts(
            report, self._verdicts(queue, {"judge_no": "YES"}), key_map=queue["key_map"]
        )
        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        # tp 1 -> 2, fp 1 -> 0, fn 1 -> 0 for a value_mismatch flip
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (2, 0, 0)
        assert doc["audited_f1"] == pytest.approx(1.0)
        assert updated["audit_summary"]["judge_no_flipped_to_yes"] == 1

    def test_judge_yes_soft_flip_to_no_removes_tp(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        updated = apply_audit_verdicts(
            report, self._verdicts(queue, {"judge_yes_soft": "NO"}), key_map=queue["key_map"]
        )
        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (0, 2, 2)
        assert doc["audited_f1"] == pytest.approx(0.0)
        assert updated["audit_summary"]["judge_yes_soft_flipped_to_no"] == 1

    def test_unmatched_row_flip_to_yes(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report, include_unmatched_rows=True)
        items = self._verdicts(queue, {"unmatched_row": "YES"})
        updated = apply_audit_verdicts(report, items, key_map=queue["key_map"])
        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        # fp row and fn row each cancelled; judge_no/judge_yes untouched
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (1, 0, 0)
        assert updated["audit_summary"]["unmatched_flipped_to_yes"] == 2

    def test_skip_verdicts_are_ignored(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        updated = apply_audit_verdicts(
            report, self._verdicts(queue, {}), key_map=queue["key_map"]
        )
        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (1, 1, 1)
        assert updated["audit_summary"]["total_reviewed"] == 0
        assert updated["audit_summary"]["judge_agreement_rate"] == 1.0

    def test_agreement_rate(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        # Both verdicts agree with the judge -> no flips
        unchanged = self._verdicts(queue, {"judge_no": "NO", "judge_yes_soft": "YES"})
        updated = apply_audit_verdicts(report, unchanged, key_map=queue["key_map"])
        assert updated["audit_summary"]["total_reviewed"] == 2
        assert updated["audit_summary"]["judge_agreement_rate"] == 1.0

    def test_unknown_audit_id_is_ignored(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        updated = apply_audit_verdicts(
            report,
            [{"audit_id": "nope", "verdict": "YES"}],
            key_map=queue["key_map"],
        )
        assert updated["audit_summary"]["total_reviewed"] == 0
        assert updated["audit_summary"]["unmatched_audit_ids"] == 1

    def test_original_report_is_not_mutated(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        apply_audit_verdicts(
            report, self._verdicts(queue, {"judge_no": "YES"}), key_map=queue["key_map"]
        )
        doc = report["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc["tp"], doc["fp"], doc["fn"]) == (1, 1, 1)
        assert "audited_f1" not in doc

    def test_accepts_embedded_key_map_report(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        payload = {
            "schema_version": 1,
            "items": self._verdicts(queue, {"judge_no": "YES"}),
            "key_map": queue["key_map"],
        }
        updated = apply_audit_verdicts(report, payload)
        assert updated["audit_summary"]["judge_no_reviewed"] == 1


@pytest.mark.unit
class TestInteractiveAudit:
    """Interactive terminal review loop."""

    def test_yes_no_skip_and_finish(self, capsys: pytest.CaptureFixture[str]) -> None:
        queue = build_blind_audit_queue(_report())
        answers = iter(["y", "s"])

        def fake_input(_prompt: str) -> str:
            return next(answers)

        reviewed = run_interactive_blind_audit(queue, input_fn=fake_input)
        assert [item["verdict"] for item in reviewed] == ["YES", None]

    def test_quit_stops_early(self) -> None:
        queue = build_blind_audit_queue(_report())
        answers = iter(["q"])

        def fake_input(_prompt: str) -> str:
            return next(answers)

        reviewed = run_interactive_blind_audit(queue, input_fn=fake_input)
        assert len(reviewed) == len(queue["items"])
        assert all(item["verdict"] is None for item in reviewed)

    def test_invalid_then_valid(self) -> None:
        queue = build_blind_audit_queue(_report())
        answers = iter(["maybe", "n", "n"])

        def fake_input(_prompt: str) -> str:
            return next(answers)

        reviewed = run_interactive_blind_audit(queue, input_fn=fake_input)
        assert [item["verdict"] for item in reviewed] == ["NO", "NO"]

    def test_empty_queue(self) -> None:
        assert run_interactive_blind_audit({"items": []}) == []


def _build_workspace(tmp_path: Path) -> Dict[str, Path]:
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
        json.dumps({"train": ["train_1"], "test": ["doc_a", "doc_b", "doc_c"]}),
        encoding="utf-8",
    )

    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir(parents=True, exist_ok=True)
    preds_by_doc = {
        "doc_a": [{"compound_id": "1a", "organism": "S. a.", "value": "8"}],
        "doc_b": [{"compound_id": "2a", "organism": "E. coli", "value": "16"}],
        "doc_c": [{"compound_id": "3a", "organism": "B. subtilis", "value": "4"}],
    }
    for doc_id, recs in preds_by_doc.items():
        (extracted_dir / f"{doc_id}.json").write_text(
            json.dumps({"extraction": {"records": recs}}),
            encoding="utf-8",
        )

    gt_path = tmp_path / "gt.csv"
    _write_csv(
        gt_path,
        ["pdf", "compound_id", "organism", "value"],
        [
            ["doc_a", "1a", "Staphylococcus aureus", "8"],  # judge YES (abbreviation)
            ["doc_b", "2a", "B. subtilis", "16"],  # judge NO, same row
            ["doc_c", "3a", "B. subtilis", "4"],
            ["doc_c", "3b", "E. coli", "64"],  # missing prediction -> fn row
        ],
    )

    return {
        "schema": schema_path,
        "splits": splits_path,
        "extracted": extracted_dir,
        "gt": gt_path,
    }


class _StubJudge:
    model = "stub-judge-v1"

    def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003, ANN204
        user_text = messages[1]["content"]
        if "Staphylococcus aureus" in user_text and "S. a." in user_text:
            return ['{"organism": {"reasoning": "abbreviation", "match": "YES"}}']
        return ['{"organism": {"match": "NO"}}']


@pytest.mark.unit
class TestRunnerAuditIntegration:
    """evaluate_extractions must expose audit inputs and the CLI must round-trip."""

    def test_report_contains_audit_inputs(self, tmp_path: Path) -> None:
        paths = _build_workspace(tmp_path)
        report = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={"post_audit": paths["gt"]},
            split="test",
            student_llm=_StubJudge(),
            enable_semantic_judge=True,
            require_cache_disabled=True,
            enable_cache=False,
        )

        doc = report["variants"]["post_audit"]["per_doc"]["doc_a"]
        assert doc["tp"] + doc["fp"] + doc["fn"] >= 1
        assert isinstance(doc["pair_results"], list)
        assert doc["pair_results"], "pair_results must be propagated for the audit queue"

        # Reports are archived as JSON, so pair evidence must be plain data.
        for pair in doc["pair_results"]:
            assert pair["pred"] is None or isinstance(pair["pred"], dict)
            assert pair["gold"] is None or isinstance(pair["gold"], dict)
        json.dumps(report)

        queue = build_blind_audit_queue(report, include_unmatched_rows=True)
        buckets = {locator["bucket"] for locator in queue["key_map"].values()}
        assert buckets == {"judge_no", "judge_yes_soft", "unmatched_row"}
        assert queue["stats"]["total_items"] >= 3

    def test_export_apply_round_trip_via_cli(self, tmp_path: Path) -> None:
        paths = _build_workspace(tmp_path)
        out_json = tmp_path / "reports" / "eval.json"
        out_md = tmp_path / "reports" / "eval.md"
        queue_path = tmp_path / "reports" / "audit_queue.json"

        common = [
            "--extracted-dir",
            str(paths["extracted"]),
            "--schema",
            str(paths["schema"]),
            "--splits-file",
            str(paths["splits"]),
            "--gt-variant",
            f"post_audit={paths['gt']}",
            "--split",
            "test",
            "--allow-cache",
            "--no-semantic-judge",
            "--output-json",
            str(out_json),
            "--output-markdown",
            str(out_md),
        ]

        assert evaluate_main([*common, "--export-audit-queue", str(queue_path)]) == 0
        assert queue_path.exists()
        key_path = queue_path.with_suffix(".key.json")
        assert key_path.exists()

        public_queue = json.loads(queue_path.read_text(encoding="utf-8"))
        assert public_queue["items"]
        assert "key_map" not in public_queue

        # Reviewer fills verdicts in place; the companion .key.json stays hidden.
        verdicts = [
            {"audit_id": item["audit_id"], "verdict": "YES"}
            for item in public_queue["items"]
        ]
        queue_path.write_text(
            json.dumps({"schema_version": 1, "items": verdicts}), encoding="utf-8"
        )

        assert evaluate_main([*common, "--apply-audit-verdicts", str(queue_path)]) == 0
        audited = json.loads(out_json.read_text(encoding="utf-8"))
        summary = audited["audit_summary"]
        assert summary["total_reviewed"] == len(public_queue["items"])
        overall = audited["variants"]["post_audit"]["overall"]
        assert "audited_micro_f1" in overall
        assert "audited_macro_f1" in overall

        md_text = out_md.read_text(encoding="utf-8")
        assert "Audited Micro F1" in md_text
        assert "Selective HITL Audit Summary" in md_text
        assert md_text == format_dual_report_markdown(audited)

    def test_report_without_audit_renders_placeholders(self, tmp_path: Path) -> None:
        paths = _build_workspace(tmp_path)
        report = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={"post_audit": paths["gt"]},
            split="test",
            enable_semantic_judge=False,
            require_cache_disabled=True,
            enable_cache=False,
        )
        md_text = format_dual_report_markdown(report)
        assert "Audited Micro F1" in md_text
        assert "Selective HITL Audit Summary" not in md_text


@pytest.mark.unit
class TestHitlAuditRegressionFixes:
    (
        "Regression coverage for multi-field unmatched_row math, judge_agreement_rate, "
        "--report-json, and judge cost."
    )

    def test_multi_field_unmatched_row_flip_adjusts_all_fields(self) -> None:
        fields = ["compound_id", "organism", "value", "unit", "assay"]
        fp_row = {
            "compound_id": "1a",
            "organism": "E. coli",
            "value": "8",
            "unit": "ug/mL",
            "assay": "MIC",
        }
        fn_row = {
            "compound_id": "2b",
            "organism": "B. subtilis",
            "value": "16",
            "unit": "ug/mL",
            "assay": "MBC",
        }
        report = {
            "provenance": {"timestamp_utc": "2026-12-13T00:00:00Z"},
            "split": "test",
            "doc_ids": ["doc_1"],
            "slices": {},
            "variants": {
                "post_audit": {
                    "overall": {
                        "doc_ids": ["doc_1"],
                        "doc_count": 1,
                        "total_gts": 1,
                        "total_preds": 1,
                        "semantic_micro_f1": 0.0,
                        "semantic_macro_f1": 0.0,
                        "strict_micro_f1": 0.0,
                        "strict_macro_f1": 0.0,
                        "per_field_f1": {f: 0.0 for f in fields},
                        "strict_per_field_f1": {f: 0.0 for f in fields},
                    },
                    "slices": {},
                    "per_doc": {
                        "doc_1": {
                            "semantic_f1": 0.0,
                            "semantic_precision": 0.0,
                            "semantic_recall": 0.0,
                            "strict_f1": 0.0,
                            "strict_precision": 0.0,
                            "strict_recall": 0.0,
                            "gts": 1,
                            "preds": 1,
                            "tp": 0,
                            "fp": 5,
                            "fn": 5,
                            "fields": {f: 0.0 for f in fields},
                            "strict_fields": {f: 0.0 for f in fields},
                            "field_correct": {f: 0 for f in fields},
                            "field_total": {f: 2 for f in fields},
                            "strict_field_correct": {f: 0 for f in fields},
                            "strict_field_total": {f: 2 for f in fields},
                            "diagnostics": {},
                            "pair_results": [
                                _pair(
                                    status="fp", pred=fp_row, gold=None, pred_index=0, gt_index=None
                                ),
                                _pair(
                                    status="fn", pred=None, gold=fn_row, pred_index=None, gt_index=0
                                ),
                            ],
                        }
                    },
                }
            },
        }
        queue = build_blind_audit_queue(report, include_unmatched_rows=True)
        verdicts = [{**it, "verdict": "YES"} for it in queue["items"]]
        updated = apply_audit_verdicts(report, verdicts, key_map=queue["key_map"])

        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (0, 0, 0)
        assert all(doc["audited_field_total"][f] == 0 for f in fields)
        assert all(doc["audited_fields"][f] == pytest.approx(1.0) for f in fields)
        # Unmatched row review must not distort LLM judge_agreement_rate
        assert updated["audit_summary"]["unmatched_reviewed"] == 2
        assert updated["audit_summary"]["judge_evaluated_reviewed"] == 0
        assert updated["audit_summary"]["judge_agreement_rate"] == 1.0
        assert updated["audit_summary"]["overall_agreement_rate"] == 0.0

    def test_judge_agreement_rate_excludes_deterministic_no(self) -> None:
        from pydantic import BaseModel

        from ae.core.evaluation.matcher import RecordMatcher

        class _Row(BaseModel):
            compound_id: str | None = None
            organism: str | None = None
            note: str | None = None

        class _Judge:
            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
                return ['{"organism": {"match": "NO", "reasoning": "different species"}}']

        matcher = RecordMatcher(
            fields_to_compare=["compound_id", "organism", "note"],
            float_tolerance=0.05,
            student_llm=_Judge(),
            enable_semantic_judge=True,
        )
        res = matcher.evaluate_pairs(
            [_Row(compound_id="1a", organism="E. coli", note=None)],
            [_Row(compound_id="1a", organism="B. subtilis", note="footnote")],
            task_name="test",
            include_diagnostics=False,
        )
        mismatched = res["pair_results"][0]["mismatched_fields"]
        assert mismatched["organism"]["judge_evaluated"] is True
        assert mismatched["note"]["judge_evaluated"] is False

        report = _report()
        pair0 = report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"][0]
        pair0["mismatched_fields"]["note"] = {
            "reason": "missing_pred",
            "pred": None,
            "gold": "footnote",
            "judge_evaluated": False,
        }
        queue = build_blind_audit_queue(report)
        items = []
        for it in queue["items"]:
            loc = queue["key_map"][it["audit_id"]]
            if loc["field"] == "note":
                v = "YES"  # deterministic missing_pred flipped by human
            elif loc["bucket"] == "judge_no":
                v = "NO"   # agree with judge
            else:
                v = "YES"  # agree with judge
            items.append({**it, "verdict": v})
        updated = apply_audit_verdicts(report, items, key_map=queue["key_map"])
        summary = updated["audit_summary"]
        assert summary["judge_evaluated_reviewed"] == 2
        assert summary["judge_evaluated_flips"] == 0
        assert summary["deterministic_no_reviewed"] == 1
        assert summary["deterministic_no_flipped_to_yes"] == 1
        assert summary["judge_agreement_rate"] == pytest.approx(1.0)
        assert summary["overall_agreement_rate"] == pytest.approx(2.0 / 3.0)

    def test_report_json_apply_skips_re_evaluation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        report = _report()
        frozen_path = tmp_path / "frozen_eval.json"
        frozen_path.write_text(json.dumps(report), encoding="utf-8")

        queue = build_blind_audit_queue(report)
        q_path, _ = save_blind_audit_queue(queue, tmp_path / "queue.json")
        answered = [{**it, "verdict": "YES"} for it in queue["items"]]
        q_path.write_text(json.dumps({"schema_version": 1, "items": answered}), encoding="utf-8")

        def _forbid(*args, **kwargs):  # noqa: ANN002, ANN003
            raise AssertionError("evaluate_extractions must not run when --report-json is provided")

        monkeypatch.setattr("ae.core.evaluation.runner.evaluate_extractions", _forbid)

        out_json = tmp_path / "audited.json"
        out_md = tmp_path / "audited.md"
        rc = evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--apply-audit-verdicts",
                str(q_path),
                "--output-json",
                str(out_json),
                "--output-markdown",
                str(out_md),
            ]
        )
        assert rc == 0
        audited = json.loads(out_json.read_text(encoding="utf-8"))
        assert audited["audit_summary"]["judge_no_flipped_to_yes"] == 1
        assert audited["variants"]["post_audit"]["per_doc"]["doc_1"]["audited_tp"] == 2

        # Reject ambiguous combination of --interactive-audit and --apply-audit-verdicts
        rc_bad = evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--interactive-audit",
                "--apply-audit-verdicts",
                str(q_path),
            ]
        )
        assert rc_bad == 1

    def test_evaluate_extractions_records_judge_cost_in_provenance(self, tmp_path: Path) -> None:
        class _CostedJudge(_StubJudge):
            def __init__(self) -> None:
                self.cumulative_cost = 0.0

            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003, ANN204
                self.cumulative_cost += 0.0125
                return super().__call__(messages, **kwargs)

        paths = _build_workspace(tmp_path)
        judge = _CostedJudge()
        report = evaluate_extractions(
            extracted_dir=paths["extracted"],
            schema_path=paths["schema"],
            splits_file=paths["splits"],
            gt_variants={"post_audit": paths["gt"]},
            split="test",
            student_llm=judge,
            enable_semantic_judge=True,
            require_cache_disabled=True,
            enable_cache=False,
        )
        assert report["provenance"]["judge_cost_usd"] == pytest.approx(judge.cumulative_cost)
        assert report["provenance"]["judge_cost_usd"] > 0.0
        md = format_dual_report_markdown(report)
        assert "cost_usd=$" in md

    def test_semopt_graph_collects_residual_judge_cost(self) -> None:
        from types import SimpleNamespace

        from ae.semantic_optimization.graph import SemanticOptimizationGraph

        graph = SemanticOptimizationGraph.__new__(SemanticOptimizationGraph)
        graph._judge_cost_total = 0.02
        ctx = SimpleNamespace(re_client=None, tier_4a_lm=None, _residual_judge_cost_usd=0.03)
        assert graph._collect_total_cost_usd(ctx) == pytest.approx(0.05)


@pytest.mark.unit
class TestBatch3HitlAuditIntegrity:
    """TDD regressions for BUG-009, BUG-010, BUG-011, and BUG-012."""

    def test_bug009_apply_audit_verdicts_idempotent_and_incremental(self) -> None:
        report = _report()
        queue = build_blind_audit_queue(report)
        by_bucket = {
            queue["key_map"][item["audit_id"]]["bucket"]: item for item in queue["items"]
        }

        # Pass 1: review only judge_no -> YES
        step1_items = [{**by_bucket["judge_no"], "verdict": "YES"}]
        audited_once = apply_audit_verdicts(report, step1_items, key_map=queue["key_map"])
        doc1 = audited_once["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc1["audited_tp"], doc1["audited_fp"], doc1["audited_fn"]) == (2, 0, 0)
        assert doc1["audited_f1"] == pytest.approx(1.0)

        # Pass 2: re-applying the exact same verdicts on the already-audited report must be
        # idempotent
        audited_twice = apply_audit_verdicts(
            audited_once, step1_items, key_map=queue["key_map"]
        )
        doc2 = audited_twice["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc2["audited_tp"], doc2["audited_fp"], doc2["audited_fn"]) == (2, 0, 0)
        assert doc2["audited_f1"] == pytest.approx(1.0)
        assert doc2["audited_fields"]["organism"] == pytest.approx(2.0 / 3.0)
        assert doc2["audited_fields"]["organism"] == pytest.approx(
            doc1["audited_fields"]["organism"]
        )
        assert audited_twice["variants"]["post_audit"]["overall"][
            "audited_micro_f1"
        ] == pytest.approx(audited_once["variants"]["post_audit"]["overall"]["audited_micro_f1"])

        # Pass 3: incremental review (add judge_yes_soft -> NO) recomputes from baseline tp/fp/fn
        step2_items = [
            {**by_bucket["judge_no"], "verdict": "YES"},
            {**by_bucket["judge_yes_soft"], "verdict": "NO"},
        ]
        audited_inc = apply_audit_verdicts(
            audited_twice, step2_items, key_map=queue["key_map"]
        )
        doc3 = audited_inc["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc3["audited_tp"], doc3["audited_fp"], doc3["audited_fn"]) == (1, 1, 1)
        assert doc3["audited_f1"] == pytest.approx(0.5)

    def test_bug010_missing_key_file_raises_and_audit_key_flag_recovers(
        self, tmp_path: Path
    ) -> None:
        report = _report()
        frozen_path = tmp_path / "frozen.json"
        frozen_path.write_text(json.dumps(report), encoding="utf-8")

        queue = build_blind_audit_queue(report)
        q_path, key_path = save_blind_audit_queue(queue, tmp_path / "audit_queue.json")
        reviewed_path = tmp_path / "audit_queue_reviewed.json"
        reviewed_items = [{**it, "verdict": "YES"} for it in queue["items"]]
        reviewed_path.write_text(
            json.dumps({"schema_version": 1, "items": reviewed_items}), encoding="utf-8"
        )

        # Missing companion .key.json must raise FileNotFoundError
        with pytest.raises(FileNotFoundError):
            load_audit_verdicts_and_keys(reviewed_path)

        # Direct apply_audit_verdicts with filled verdicts and no key_map / inline locators must
        # raise
        with pytest.raises(ValueError):
            apply_audit_verdicts(report, reviewed_items)

        # CLI without --audit-key on renamed verdicts file must fail with non-zero exit
        out_json = tmp_path / "out.json"
        rc_fail = evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--apply-audit-verdicts",
                str(reviewed_path),
                "--output-json",
                str(out_json),
            ]
        )
        assert rc_fail == 1
        assert not out_json.exists()

        # CLI with explicit --audit-key succeeds and applies verdicts
        rc_ok = evaluate_main(
            [
                "--report-json",
                str(frozen_path),
                "--apply-audit-verdicts",
                str(reviewed_path),
                "--audit-key",
                str(key_path),
                "--output-json",
                str(out_json),
            ]
        )
        assert rc_ok == 0
        audited = json.loads(out_json.read_text(encoding="utf-8"))
        assert audited["audit_summary"]["total_reviewed"] == len(reviewed_items)
        assert audited["audit_summary"]["judge_no_flipped_to_yes"] == 1

    def test_bug011_unmatched_row_empty_parity_with_record_matcher(self) -> None:
        import math

        from pydantic import BaseModel

        from ae.core.evaluation.matcher import RecordMatcher

        class _Row(BaseModel):
            compound_id: Any = None
            target_relation: Any = None
            bacteria: Any = None
            nan_field: Any = None
            dict_field: Any = None

        fields = ["compound_id", "target_relation", "bacteria", "nan_field", "dict_field"]
        fp_row = _Row(
            compound_id="C-1",
            target_relation="-",
            bacteria="N/A",
            nan_field=float("nan"),
            dict_field={"k": None},
        )
        fn_row = _Row(
            compound_id="C-2",
            target_relation="none",
            bacteria="—",
            nan_field=float("nan"),
            dict_field={"nested": {"a": None}},
        )

        matcher = RecordMatcher(
            fields_to_compare=fields,
            float_tolerance=0.05,
            enable_semantic_judge=False,
        )
        # Compute exact RecordMatcher counts for unmatched FP and FN rows
        fp_only = matcher.evaluate_pairs([fp_row], [], task_name="t", include_diagnostics=False)
        fn_only = matcher.evaluate_pairs([], [fn_row], task_name="t", include_diagnostics=False)
        assert fp_only["fp"] == 2  # compound_id, target_relation="-"; bacteria="N/A" is NA
        assert fn_only["fn"] == 3  # compound_id, target_relation="none", bacteria="—"

        report = {
            "provenance": {"timestamp_utc": "2026-12-14T00:00:00Z"},
            "split": "test",
            "doc_ids": ["doc_1"],
            "slices": {},
            "variants": {
                "post_audit": {
                    "overall": {
                        "doc_ids": ["doc_1"],
                        "doc_count": 1,
                        "total_gts": 1,
                        "total_preds": 1,
                        "semantic_micro_f1": 0.0,
                        "semantic_macro_f1": 0.0,
                        "strict_micro_f1": 0.0,
                        "strict_macro_f1": 0.0,
                        "per_field_f1": {f: 0.0 for f in fields},
                        "strict_per_field_f1": {f: 0.0 for f in fields},
                    },
                    "slices": {},
                    "per_doc": {
                        "doc_1": {
                            "semantic_f1": 0.0,
                            "semantic_precision": 0.0,
                            "semantic_recall": 0.0,
                            "strict_f1": 0.0,
                            "strict_precision": 0.0,
                            "strict_recall": 0.0,
                            "gts": 1,
                            "preds": 1,
                            "tp": 0,
                            "fp": fp_only["fp"],
                            "fn": fn_only["fn"],
                            "fields": {f: 0.0 for f in fields},
                            "strict_fields": {f: 0.0 for f in fields},
                            "field_correct": {f: 0 for f in fields},
                            "field_total": {
                                f: fp_only["field_total"][f] + fn_only["field_total"][f]
                                for f in fields
                            },
                            "strict_field_correct": {f: 0 for f in fields},
                            "strict_field_total": {
                                f: fp_only["field_total"][f] + fn_only["field_total"][f]
                                for f in fields
                            },
                            "diagnostics": {},
                            "pair_results": [
                                _pair(
                                    status="fp",
                                    pred=fp_row.model_dump(),
                                    gold=None,
                                    pred_index=0,
                                    gt_index=None,
                                ),
                                _pair(
                                    status="fn",
                                    pred=None,
                                    gold=fn_row.model_dump(),
                                    pred_index=None,
                                    gt_index=0,
                                ),
                            ],
                        }
                    },
                }
            },
        }
        queue = build_blind_audit_queue(report, include_unmatched_rows=True)
        locs_by_status = {loc["status"]: loc for loc in queue["key_map"].values()}
        assert set(locs_by_status["fp"]["row_fields"]) == {"compound_id", "target_relation"}
        assert locs_by_status["fp"]["field_count"] == 2
        assert set(locs_by_status["fn"]["row_fields"]) == {
            "compound_id",
            "target_relation",
            "bacteria",
        }
        assert locs_by_status["fn"]["field_count"] == 3

        verdicts = [{**it, "verdict": "YES"} for it in queue["items"]]
        updated = apply_audit_verdicts(report, verdicts, key_map=queue["key_map"])
        doc = updated["variants"]["post_audit"]["per_doc"]["doc_1"]
        assert (doc["audited_tp"], doc["audited_fp"], doc["audited_fn"]) == (0, 0, 0)
        assert all(doc["audited_field_total"][f] == 0 for f in fields)
        assert not any(
            isinstance(v, float) and math.isnan(v)
            for item in queue["items"]
            for v in (item.get("pred_row_context") or {}).values()
        )

    def test_bug012_judge_evaluated_false_when_llm_missing_or_fails(self) -> None:
        from pydantic import BaseModel

        from ae.core.evaluation.matcher import RecordMatcher

        class _Row(BaseModel):
            compound_id: str | None = None
            a: str | None = None
            b: str | None = None

        pred = [_Row(compound_id="1", a="foo", b="bar")]
        gold = [_Row(compound_id="1", a="baz", b="qux")]

        # 1. student_llm=None with enable_semantic_judge=True
        m_none = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=None,
            enable_semantic_judge=True,
        )
        res_none = m_none.evaluate_pairs(pred, gold, task_name="t", include_diagnostics=False)
        mm_none = res_none["pair_results"][0]["mismatched_fields"]
        assert mm_none["a"]["judge_evaluated"] is False
        assert mm_none["b"]["judge_evaluated"] is False

        # 2. API exception -> judge_evaluated must be False
        class _ApiErrLLM:
            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
                raise RuntimeError("HTTP 503")

        m_err = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=_ApiErrLLM(),
            enable_semantic_judge=True,
        )
        res_err = m_err.evaluate_pairs(pred, gold, task_name="t", include_diagnostics=False)
        assert res_err["judge_api_errors"] == 1
        mm_err = res_err["pair_results"][0]["mismatched_fields"]
        assert mm_err["a"]["judge_evaluated"] is False
        assert mm_err["b"]["judge_evaluated"] is False

        # 3. Unparseable response -> judge_evaluated must be False
        class _BadJsonLLM:
            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
                return ["not valid json at all"]

        m_parse = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=_BadJsonLLM(),
            enable_semantic_judge=True,
        )
        res_parse = m_parse.evaluate_pairs(pred, gold, task_name="t", include_diagnostics=False)
        assert res_parse["judge_parse_failures"] == 1
        mm_parse = res_parse["pair_results"][0]["mismatched_fields"]
        assert mm_parse["a"]["judge_evaluated"] is False
        assert mm_parse["b"]["judge_evaluated"] is False

        # 4. Partial JSON omitting 'b' -> 'a' is judge_evaluated=True, missing 'b' is False
        class _PartialLLM:
            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
                return ['{"a": {"match": "NO", "reasoning": "different"}}']

        m_partial = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=_PartialLLM(),
            enable_semantic_judge=True,
        )
        res_partial = m_partial.evaluate_pairs(pred, gold, task_name="t", include_diagnostics=False)
        assert res_partial["judge_parse_failures"] == 1
        mm_partial = res_partial["pair_results"][0]["mismatched_fields"]
        assert mm_partial["a"]["judge_evaluated"] is True
        assert mm_partial["b"]["judge_evaluated"] is False

        # 5. Batch judge API error and batch partial missing field
        pred2 = [
            _Row(compound_id="1", a="foo", b="bar"),
            _Row(compound_id="2", a="baz", b="qux"),
        ]
        gold2 = [
            _Row(compound_id="1", a="foo2", b="bar2"),
            _Row(compound_id="2", a="baz2", b="qux2"),
        ]
        m_batch_err = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=_ApiErrLLM(),
            enable_semantic_judge=True,
        )
        res_batch_err = m_batch_err.evaluate_pairs(
            pred2, gold2, task_name="t", include_diagnostics=False
        )
        assert res_batch_err["judge_api_errors"] == 1
        for pair_r in res_batch_err["pair_results"]:
            assert pair_r["mismatched_fields"]["a"]["judge_evaluated"] is False
            assert pair_r["mismatched_fields"]["b"]["judge_evaluated"] is False

        class _PartialBatchLLM:
            def __call__(self, messages, **kwargs):  # noqa: ANN001, ANN003
                return [
                    '{"0": {"a": {"match": "NO", "reasoning": "diff"}}, '
                    '"1": {"a": {"match": "NO", "reasoning": "diff"}, '
                    '"b": {"match": "NO", "reasoning": "diff"}}}'
                ]

        m_batch_partial = RecordMatcher(
            fields_to_compare=["compound_id", "a", "b"],
            float_tolerance=0.05,
            student_llm=_PartialBatchLLM(),
            enable_semantic_judge=True,
        )
        res_batch_partial = m_batch_partial.evaluate_pairs(
            pred2, gold2, task_name="t", include_diagnostics=False
        )
        assert res_batch_partial["judge_parse_failures"] == 1
        assert (
            res_batch_partial["pair_results"][0]["mismatched_fields"]["a"]["judge_evaluated"]
            is True
        )
        assert (
            res_batch_partial["pair_results"][0]["mismatched_fields"]["b"]["judge_evaluated"]
            is False
        )
        assert (
            res_batch_partial["pair_results"][1]["mismatched_fields"]["a"]["judge_evaluated"]
            is True
        )
        assert (
            res_batch_partial["pair_results"][1]["mismatched_fields"]["b"]["judge_evaluated"]
            is True
        )

        # Verify HITL audit does NOT penalize judge_agreement_rate for unevaluated fields
        report = _report()
        report["variants"]["post_audit"]["per_doc"]["doc_1"]["pair_results"] = [
            {
                "status": "field_mismatch",
                "pred_index": 0,
                "gt_index": 0,
                "pred": pred[0].model_dump(),
                "gold": gold[0].model_dump(),
                "matched_fields": ["compound_id"],
                "strict_matched_fields": ["compound_id"],
                "soft_matched_fields": [],
                "soft_match_details": {},
                "mismatched_fields": mm_err,
                "judge_reasoning": {},
                "diagnostic_tag": None,
            }
        ]
        queue = build_blind_audit_queue(report)
        verdicts = [{**it, "verdict": "YES"} for it in queue["items"]]
        updated = apply_audit_verdicts(report, verdicts, key_map=queue["key_map"])
        summary = updated["audit_summary"]
        assert summary["judge_evaluated_reviewed"] == 0
        assert summary["judge_evaluated_flips"] == 0
        assert summary["deterministic_no_reviewed"] == 2
        assert summary["deterministic_no_flipped_to_yes"] == 2
        assert summary["judge_agreement_rate"] == 1.0

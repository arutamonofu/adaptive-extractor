"""Unit tests for Milestone M5 evaluation enhancements (F5, F13, F14, F16, F24, F26)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import dspy
import pandas as pd
import pytest
from pydantic import BaseModel

from ae.core.evaluation.matcher import RecordMatcher
from ae.core.evaluation.metrics import TaskMetric
from ae.core.evaluation.runner import evaluate_extractions
from ae.core.evaluation.runner import main as evaluate_main
from ae.core.schema.config import FieldSpec, SchemaConfig
from ae.core.schema.loader import save_schema_to_yaml
from ae.core.schema.validators import FieldValidatorSpec
from tests.unit.e2e_offline.conftest import build_isolated_config_dir, build_synthetic_dataset


class _SubRecord(BaseModel):
    channel: str
    reading: float
    note: str | None = None


@pytest.mark.unit
class TestM5EvaluationRunnerDataset:
    """F5: ae-evaluate --dataset and --dataset-root CLI wiring."""

    def test_ae_evaluate_dataset_and_dataset_root_resolves_paths(self, tmp_path: Path) -> None:
        ds = build_synthetic_dataset(
            tmp_path,
            dataset_name="m5_eval_ds",
            num_docs=4,
            include_extracted_json=True,
        )
        cfg_dir = build_isolated_config_dir(tmp_path)
        out_json = tmp_path / "reports" / "m5_eval.json"

        rc = evaluate_main(
            [
                "--config",
                str(cfg_dir),
                "--dataset",
                "m5_eval_ds",
                "--dataset-root",
                str(ds["dataset_root"]),
                "--split",
                "test",
                "--no-semantic-judge",
                "--output-json",
                str(out_json),
            ]
        )
        assert rc == 0
        assert out_json.exists()
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert payload["split"] == "test"
        assert "post_audit" in payload["variants"]
        assert "pre_audit" not in payload["variants"]
        assert payload["variants"]["post_audit"]["overall"]["strict_micro_f1"] == pytest.approx(1.0)

    def test_ae_evaluate_dataset_includes_pre_audit_when_corrected_gt_exists(
        self, tmp_path: Path
    ) -> None:
        ds = build_synthetic_dataset(
            tmp_path,
            dataset_name="m5_eval_pre",
            num_docs=4,
            include_extracted_json=True,
        )
        cfg_dir = build_isolated_config_dir(tmp_path)
        sem_dir = tmp_path / "data" / "interim" / "m5_eval_pre" / "semantic_optimization"
        sem_dir.mkdir(parents=True, exist_ok=True)
        corrected_gt = sem_dir / "ground_truth_corrected.csv"
        corrected_gt.write_text(ds["gt_path"].read_text(encoding="utf-8"), encoding="utf-8")

        out_json = tmp_path / "reports" / "m5_both.json"
        rc = evaluate_main(
            [
                "--config",
                str(cfg_dir),
                "--dataset",
                "m5_eval_pre",
                "--dataset-root",
                str(ds["dataset_root"]),
                "--split",
                "test",
                "--no-semantic-judge",
                "--output-json",
                str(out_json),
            ]
        )
        assert rc == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert set(payload["variants"].keys()) == {"pre_audit", "post_audit"}

    def test_ae_evaluate_dataset_explicit_cli_flags_override(self, tmp_path: Path) -> None:
        ds = build_synthetic_dataset(
            tmp_path,
            dataset_name="m5_override_ds",
            num_docs=4,
            include_extracted_json=True,
        )
        cfg_dir = build_isolated_config_dir(tmp_path)
        custom_gt = tmp_path / "custom_gt.csv"
        custom_gt.write_text(ds["gt_path"].read_text(encoding="utf-8"), encoding="utf-8")
        out_json = tmp_path / "reports" / "m5_override.json"

        rc = evaluate_main(
            [
                "--config",
                str(cfg_dir),
                "--dataset",
                "m5_override_ds",
                "--dataset-root",
                str(ds["dataset_root"]),
                "--gt-variant",
                f"custom={custom_gt}",
                "--split",
                "test",
                "--no-semantic-judge",
                "--output-json",
                str(out_json),
            ]
        )
        assert rc == 0
        payload = json.loads(out_json.read_text(encoding="utf-8"))
        assert list(payload["variants"].keys()) == ["custom"]


@pytest.mark.unit
class TestM5DecimalAndExtendedQuantities:
    """F13: Decimal separator and extended quantity formats in RecordMatcher."""

    def test_field_spec_decimal_comma_without_numeric_validator(self) -> None:
        matcher = RecordMatcher(
            fields_to_compare=["plain_str", "eu_str", "eu_float"],
            float_tolerance=0.05,
            enable_semantic_judge=False,
            field_specs={
                "plain_str": FieldSpec(type=str),
                "eu_str": FieldSpec(type=str, decimal_separator=",", thousands_sep=False),
                "eu_float": FieldSpec(type=float, decimal_separator=",", thousands_sep=False),
            },
        )
        assert matcher._is_match("1,2", "1.2", field_name="plain_str") is False
        assert matcher._is_match("19,1", "19.1", field_name="eu_str") is True
        assert matcher._is_match("19,125", "19.125", field_name="eu_str") is True
        assert matcher._is_match("1,5 × 10^4", "15000", field_name="eu_str") is True
        assert matcher._is_match("19,125", 19.125, field_name="eu_float") is True

        rep = matcher.evaluate_pairs(
            [SimpleNamespace(plain_str="1,2", eu_str="19,1", eu_float="19,125")],
            [SimpleNamespace(plain_str="1.2", eu_str="19.1", eu_float=19.125)],
        )
        assert rep["field_scores"]["plain_str"] == pytest.approx(0.0)
        assert rep["field_scores"]["eu_str"] == pytest.approx(1.0)
        assert rep["field_scores"]["eu_float"] == pytest.approx(1.0)

    def test_alignment_similarity_supports_decimal_comma_and_sci_scaling(self) -> None:
        matcher = RecordMatcher(
            fields_to_compare=["val"],
            float_tolerance=0.05,
            field_specs={"val": FieldSpec(type=str, decimal_separator=",", thousands_sep=False)},
        )
        assert matcher._field_alignment_similarity("19,1", "19.1", field_name="val") == 1.0
        assert matcher._field_alignment_similarity(
            "1,5 × 10^3", "1.5", field_name="val"
        ) == pytest.approx(0.35)
        assert matcher._field_alignment_similarity(
            "50,0%", "51,0%", field_name="val"
        ) == pytest.approx(1.0)
        tight_matcher = RecordMatcher(
            fields_to_compare=["val"],
            float_tolerance=0.05,
        )
        assert tight_matcher._field_alignment_similarity(
            "50,0%", "51,0%", field_name="val"
        ) == pytest.approx(0.45)

    def test_evaluate_extractions_forwards_schema_decimal_and_unit_pairs(
        self, tmp_path: Path
    ) -> None:
        schema = SchemaConfig(
            name="m5_schema_fwd",
            fields={
                "record_id": FieldSpec(type=str, required=True),
                "stability": FieldSpec(
                    type=str,
                    required=False,
                    decimal_separator=",",
                    thousands_sep=False,
                ),
                "stability_uom": FieldSpec(type=str, required=False),
            },
            compare_fields=["record_id", "stability", "stability_uom"],
            unit_pairs=[("stability", "stability_uom")],
        )
        schema_path = tmp_path / "schema.yaml"
        save_schema_to_yaml(schema, schema_path)

        splits_path = tmp_path / "splits.json"
        splits_path.write_text(json.dumps({"test": ["doc_1"]}), encoding="utf-8")

        gt_path = tmp_path / "gt.csv"
        pd.DataFrame(
            [{"pdf": "doc_1.pdf", "record_id": "R1", "stability": "19,1", "stability_uom": "lgK"}]
        ).to_csv(gt_path, index=False)

        ext_dir = tmp_path / "extracted"
        ext_dir.mkdir()
        (ext_dir / "doc_1.json").write_text(
            json.dumps(
                {
                    "extraction": {
                        "records": [
                            {"record_id": "R1", "stability": "19.1", "stability_uom": "lgK"}
                        ]
                    }
                }
            ),
            encoding="utf-8",
        )

        rep = evaluate_extractions(
            extracted_dir=ext_dir,
            schema_path=schema_path,
            splits_file=splits_path,
            gt_variants={"raw": gt_path},
            split="test",
            enable_semantic_judge=False,
        )
        assert rep["variants"]["raw"]["overall"]["strict_micro_f1"] == pytest.approx(1.0)


@pytest.mark.unit
class TestM5OrderIndependentCollections:
    """F16: Order-independent list, dict, SubRecord matching and empty NA semantics."""

    def test_list_multiset_duplicates_and_float_tolerance(self) -> None:
        matcher = RecordMatcher(
            fields_to_compare=["tags", "nums"],
            float_tolerance=0.05,
            field_specs={
                "nums": FieldSpec(
                    type="list[float]",
                    required=False,
                    decimal_separator=",",
                    thousands_sep=False,
                )
            },
        )
        assert matcher._is_match(["a", "a", "b"], ["a", "b", "b"]) is False
        assert matcher._is_match([1.0, 2.0], [2.02, 1.01]) is True
        assert matcher._is_match(["1,5", "2,5"], [2.5, 1.5], field_name="nums") is True

    def test_subrecord_basemodel_vs_dict_and_empty_collection_tn(self) -> None:
        matcher = RecordMatcher(
            fields_to_compare=["record_id", "tags", "conditions", "subs"],
            float_tolerance=0.05,
            enable_semantic_judge=False,
        )
        gt = [
            SimpleNamespace(
                record_id="R1",
                tags=[],
                conditions={"T": None},
                subs=[_SubRecord(channel="UV", reading=254.0, note=None)],
            )
        ]
        pred = [
            SimpleNamespace(
                record_id="R1",
                tags=None,
                conditions={},
                subs=[{"channel": "UV", "reading": 255.0}],
            )
        ]
        rep = matcher.evaluate_pairs(pred, gt)
        assert rep["f1"] == pytest.approx(1.0)
        # Empty tags & all-None conditions skipped as True Negative (field_total == 0)
        assert rep["field_total"]["tags"] == 0
        assert rep["field_total"]["conditions"] == 0
        assert rep["field_total"]["subs"] == 1


@pytest.mark.unit
class TestM5UnitPairsAndScaling:
    """F14 & F24: unit_pairs, compact judge context, projection hash, weights, TaskMetric."""

    def test_explicit_unit_pairs_and_incompatible_unit_isolation(self) -> None:
        calls: List[Dict[str, str]] = []

        class _Judge:
            model = "stub-judge"

            def __call__(self, messages: List[Dict[str, str]], **kwargs: Any) -> List[str]:
                calls.append({"user": messages[1]["content"]})
                return [
                    json.dumps(
                        {
                            "dose_amt": {"reasoning": "converted", "match": "YES"},
                            "dose_uom": {"reasoning": "compatible", "match": "YES"},
                        }
                    )
                ]

        matcher = RecordMatcher(
            fields_to_compare=["record_id", "dose_amt", "dose_uom", "mass_amt", "mass_uom"],
            float_tolerance=0.05,
            student_llm=_Judge(),
            enable_semantic_judge=True,
            unit_pairs=[("dose_amt", "dose_uom"), ("mass_amt", "mass_uom")],
            field_validators={
                "dose_amt": [FieldValidatorSpec(name="numeric_quantity")],
                "dose_uom": [FieldValidatorSpec(name="unit")],
                "mass_amt": [FieldValidatorSpec(name="numeric_quantity")],
                "mass_uom": [FieldValidatorSpec(name="unit")],
            },
        )
        gt = [
            SimpleNamespace(
                record_id="R1", dose_amt="0.5", dose_uom="mg", mass_amt="10", mass_uom="kg"
            )
        ]
        pred = [
            SimpleNamespace(
                record_id="R1", dose_amt="500", dose_uom="ug", mass_amt="1000", mass_uom="m"
            )
        ]

        rep = matcher.evaluate_pairs(pred, gt, task_name="custom_pairs")
        assert len(calls) == 1
        assert "dose_amt" in calls[0]["user"]
        assert "- mass_amt:" not in calls[0]["user"]
        assert rep["field_scores"]["dose_amt"] == pytest.approx(1.0)
        assert rep["field_scores"]["mass_amt"] == pytest.approx(0.0)
        assert rep["field_scores"]["mass_uom"] == pytest.approx(0.0)

    def test_sparse_64_col_alignment_keeps_valid_pair_for_judge(self) -> None:
        cols = ["record_id", "entity_label"] + [f"attr_{i:02d}" for i in range(62)]
        calls: List[str] = []

        class _Judge:
            model = "stub-judge"

            def __call__(self, messages: List[Dict[str, str]], **kwargs: Any) -> List[str]:
                calls.append(messages[1]["content"])
                return ['{"entity_label": {"reasoning": "same", "match": "YES"}}']

        matcher = RecordMatcher(
            fields_to_compare=cols,
            float_tolerance=0.05,
            student_llm=_Judge(),
            enable_semantic_judge=True,
        )
        gt_row = {c: None for c in cols}
        pred_row = {c: None for c in cols}
        gt_row.update({"record_id": "R1", "entity_label": "Compound Alpha"})
        pred_row.update({"record_id": "R1", "entity_label": "Alpha"})

        rep = matcher.evaluate_pairs(
            [SimpleNamespace(**pred_row)],
            [SimpleNamespace(**gt_row)],
            task_name="wide64",
        )
        assert len(calls) == 1
        assert rep["f1"] == pytest.approx(1.0)
        assert "attr_50" not in calls[0]

    def test_task_metric_forwards_unit_pairs_field_specs_and_diagnostics_false(self) -> None:
        calls: List[bool] = []
        metric = TaskMetric(
            task_config={
                "name": "m5_metric",
                "compare_fields": ["record_id", "eu_val", "eu_uom"],
                "unit_pairs": [("eu_val", "eu_uom")],
                "field_specs": {
                    "eu_val": FieldSpec(type=str, decimal_separator=",", thousands_sep=False)
                },
            },
            float_tolerance=0.05,
            enable_semantic_judge=False,
            max_judge_batch_size=4,
            min_alignment_score=0.3,
        )
        assert metric.matcher.unit_pairs == [("eu_val", "eu_uom")]
        assert metric.matcher.max_judge_batch_size == 4
        assert metric.matcher.min_alignment_score == pytest.approx(0.3)

        orig_report = metric.matcher.get_detailed_report

        def _spy(*args: Any, **kwargs: Any) -> Dict[str, Any]:
            calls.append(bool(kwargs.get("include_diagnostics", True)))
            return orig_report(*args, **kwargs)

        metric.matcher.get_detailed_report = _spy  # type: ignore[method-assign]
        score = metric(
            dspy.Example(
                extracted_data={"records": [{"record_id": "1", "eu_val": "19,1", "eu_uom": "lgK"}]}
            ),
            dspy.Prediction(
                extracted_data={"records": [{"record_id": "1", "eu_val": "19.1", "eu_uom": "lgK"}]}
            ),
        )
        assert score == pytest.approx(1.0)
        assert calls == [False]

"""Tests for null-contract normalization, target typing, GT loading, and matcher parity."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from ae.core.evaluation.matcher import RecordMatcher
from ae.core.schema import (
    FieldSpec,
    SchemaConfig,
    create_all_models,
    create_row_converter,
    is_missing_value_marker,
    load_schema_from_yaml,
    normalize_missing_value,
)
from ae.core.storage.ground_truth import load_ground_truth
from ae.extraction.sanity import (
    normalize_output_missing_markers,
    validate_output_field_validators,
)

CONFIG_DIR = Path(__file__).resolve().parents[3] / "config"


@pytest.mark.unit
class TestMissingValueNormalization:
    @pytest.mark.parametrize(
        "raw",
        ["NaN", "nan", " N/A ", "null", "NULL", "", "   ", float("nan")],
    )
    def test_missing_markers_are_canonicalized_to_none(self, raw):
        assert is_missing_value_marker(raw) is True
        assert normalize_missing_value(raw) is None

    def test_non_missing_values_are_preserved(self):
        assert is_missing_value_marker("None") is False
        assert normalize_missing_value("19.1") == "19.1"
        assert normalize_missing_value(19.1) == 19.1
        assert normalize_missing_value(0) == 0


@pytest.mark.unit
class TestTargetSchemaAndDynamicModels:
    def test_production_target_is_optional_numeric_with_null_contract(self):
        cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
        spec = cfg.fields["target"]
        assert spec.type is float
        assert spec.required is False
        assert spec.decimal_separator == ","
        assert spec.thousands_sep is False
        assert "null" in spec.description.lower()
        assert "nan" not in spec.description.lower()

    def test_production_target_model_normalizes_missing_and_decimal_comma(self):
        cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
        record_model, _ = create_all_models(cfg)

        assert record_model(compound_id="A", target=None).target is None
        assert record_model(compound_id="A", target="19,1").target == pytest.approx(19.1)
        assert record_model(compound_id="A", target="19.10").target == pytest.approx(19.1)
        assert record_model(compound_id="A", target=" 19,1 ").target == pytest.approx(19.1)
        for marker in ("NaN", "nan", "N/A", "null", "", "   "):
            assert record_model(compound_id="A", target=marker).target is None

    def test_gt_loader_normalizes_markers_and_decimal_comma(self, tmp_path):
        cfg = SchemaConfig(
            name="null_contract_gt",
            fields={
                "compound_id": FieldSpec(type=str, required=True),
                "target": FieldSpec(
                    type=float,
                    required=False,
                    decimal_separator=",",
                    thousands_sep=False,
                ),
            },
            compare_fields=["compound_id", "target"],
        )
        record_model, _ = create_all_models(cfg)
        converter = create_row_converter(cfg, record_model)

        csv_path = tmp_path / "gt.csv"
        csv_path.write_text(
            "pdf,compound_id,target\n"
            'doc1,A,"19,1"\n'
            "doc1,B,NaN\n"
            "doc1,C,N/A\n"
            "doc1,D,null\n"
            "doc1,E,\n",
            encoding="utf-8",
        )
        gt = load_ground_truth(csv_path, converter)
        records = gt["doc1"]
        assert len(records) == 5
        assert records[0].target == pytest.approx(19.1)
        assert all(rec.target is None for rec in records[1:])

        raw_record = converter(
            {"compound_id": "A", "target": "NaN"}
        )
        assert raw_record is not None
        assert raw_record.target is None
        raw_na = converter({"compound_id": "B", "target": "N/A"})
        assert raw_na is not None
        assert raw_na.target is None

    def test_postprocessing_normalizes_constructed_records_and_dicts(self):
        cfg = SchemaConfig(
            name="postprocess_null_contract",
            fields={
                "compound_id": FieldSpec(type=str, required=True),
                "target": FieldSpec(type=float, required=False),
            },
            compare_fields=["compound_id", "target"],
        )
        record_model, header_model = create_all_models(cfg)

        # Simulate a legacy/bypassed record that still carries a string marker.
        legacy = record_model.model_construct(compound_id="A", target="NaN")
        assert legacy.target == "NaN"
        normalize_output_missing_markers(legacy, output_model=header_model)
        assert legacy.target is None

        legacy_validated = record_model.model_construct(compound_id="A", target="N/A")
        validate_output_field_validators(legacy_validated, output_model=header_model)
        assert legacy_validated.target is None

        raw_output = {"records": [{"compound_id": "A", "target": "null"}]}
        normalized = normalize_output_missing_markers(raw_output, output_model=header_model)
        assert normalized["records"][0]["target"] is None


@pytest.mark.unit
class TestMatcherNullAndNumericParity:
    @staticmethod
    def _matcher() -> RecordMatcher:
        cfg = load_schema_from_yaml(CONFIG_DIR / "schema.yaml")
        return RecordMatcher(
            fields_to_compare=["target"],
            float_tolerance=cfg.float_tolerance,
            enable_semantic_judge=False,
            field_specs=cfg.fields,
        )

    @pytest.mark.parametrize("pred", [None, "NaN", "nan", "N/A", "null", "", "   "])
    def test_none_gt_with_missing_marker_is_true_negative_not_fp(self, pred):
        matcher = self._matcher()
        assert matcher._is_match(pred, None, field_name="target") is True

        field_correct = {"target": 0}
        field_total = {"target": 0}
        tp, fp, fn, *_ = matcher._process_aligned_pair(
            SimpleNamespace(target=pred),
            SimpleNamespace(target=None),
            field_correct,
            field_total,
            "chelate_metal_complexes",
        )
        assert (tp, fp, fn) == (0, 0, 0)

        report = matcher.evaluate_pairs(
            [SimpleNamespace(target=pred)],
            [SimpleNamespace(target=None)],
            task_name="chelate_metal_complexes",
            include_diagnostics=False,
        )
        assert report["fp"] == 0
        assert report["fn"] == 0

    def test_numeric_equivalence_uses_schema_float_type_and_decimal_comma(self):
        matcher = self._matcher()
        assert matcher._is_match("19.10", 19.1, field_name="target") is True
        assert matcher._is_match("19,1", 19.1, field_name="target") is True
        assert matcher._is_match("19,1", "19.10", field_name="target") is True
        assert matcher._is_match("19,10", "19.1", field_name="target") is True

        field_correct = {"target": 0}
        field_total = {"target": 0}
        tp, fp, fn, *_ = matcher._process_aligned_pair(
            SimpleNamespace(target="19.10"),
            SimpleNamespace(target=19.1),
            field_correct,
            field_total,
            "chelate_metal_complexes",
        )
        assert (tp, fp, fn) == (1, 0, 0)

    def test_numeric_equivalence_with_float_schema_without_explicit_separator(self):
        matcher = RecordMatcher(
            fields_to_compare=["value"],
            float_tolerance=0.05,
            enable_semantic_judge=False,
            field_specs={"value": FieldSpec(type=float, required=False)},
        )
        assert matcher._is_match("19,1", "19.1", field_name="value") is True
        assert matcher._is_match("19.10", 19.1, field_name="value") is True
        assert matcher._is_match("19,1", 25.0, field_name="value") is False
        assert math.isclose(19.1, 19.1)

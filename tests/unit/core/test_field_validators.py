"""Unit tests for declarative field validators, registry, and schema integration."""

from __future__ import annotations

import sys

import pandas as pd
import pytest

from ae.core.schema import (
    FieldSpec,
    FieldValidationResult,
    FieldValidatorSpec,
    SchemaConfig,
    create_all_models,
    create_row_converter,
    extract_field_validators,
    load_schema_from_yaml,
    register_field_validator,
    save_schema_to_yaml,
    unregister_field_validator,
)
from ae.core.schema.dynamic_models import extract_schema_field_constraints
from ae.core.schema.validators import validate_field_value


def custom_even_length_validator(value: str) -> tuple[bool, str | None]:
    """Sample external validator callable for dotted-path testing."""
    if len(value) % 2 != 0:
        return False, "length must be even"
    return True, None


@pytest.mark.unit
class TestCoreDeclarativeValidators:
    def test_not_regex_and_forbidden_substrings(self):
        not_regex_spec = FieldValidatorSpec(
            name="not_regex",
            params={"patterns": [r"\[\*:\d+\]", r"\bTBD\b"]},
        )
        assert validate_field_value(not_regex_spec, "Fe3O4", field_name="formula").valid is True
        res_bad = validate_field_value(not_regex_spec, "c1ccc([*:1])cc1", field_name="formula")
        assert res_bad.valid is False
        assert "[*:1]" in (res_bad.error or "")

        res_tbd = validate_field_value(not_regex_spec, "Value is TBD", field_name="formula")
        assert res_tbd.valid is False

        sub_spec = FieldValidatorSpec(
            name="forbidden_substrings",
            params={"substrings": ["[Unparsed", "TODO"], "case_sensitive": False},
        )
        assert validate_field_value(sub_spec, "valid text", field_name="note").valid is True
        assert (
            validate_field_value(sub_spec, "contains todo item", field_name="note").valid is False
        )

    def test_regex_non_empty_and_length(self):
        regex_spec = FieldValidatorSpec(
            name="regex",
            params={"pattern": r"^[A-Z]{2}-\d+$", "fullmatch": True},
        )
        assert validate_field_value(regex_spec, "AB-123", field_name="code").valid is True
        assert validate_field_value(regex_spec, "ab-123", field_name="code").valid is False

        non_empty_spec = FieldValidatorSpec(name="non_empty")
        assert (
            validate_field_value(non_empty_spec, "   ", field_name="code", required=False).valid
            is False
        )
        assert (
            validate_field_value(non_empty_spec, None, field_name="code", required=False).valid
            is True
        )

        len_spec = FieldValidatorSpec(name="length", params={"min_length": 2, "max_length": 5})
        assert validate_field_value(len_spec, "abc", field_name="code").valid is True
        assert validate_field_value(len_spec, "a", field_name="code").valid is False
        assert validate_field_value(len_spec, "abcdef", field_name="code").valid is False

    def test_custom_registration_and_dotted_callable(self):
        register_field_validator(
            "starts_with_cif",
            lambda v: FieldValidationResult(
                valid=str(v).startswith("data_"), value=v, error="must start with data_"
            ),
        )
        try:
            spec = FieldValidatorSpec(name="starts_with_cif")
            assert validate_field_value(spec, "data_123", field_name="cif").valid is True
            res = validate_field_value(spec, "bad_123", field_name="cif")
            assert res.valid is False
            assert "data_" in (res.error or "")
        finally:
            unregister_field_validator("starts_with_cif")

        dotted_spec = FieldValidatorSpec(
            name=f"{__name__}:custom_even_length_validator",
            callable_path=f"{__name__}:custom_even_length_validator",
        )
        assert validate_field_value(dotted_spec, "abcd", field_name="tag").valid is True
        res_odd = validate_field_value(dotted_spec, "abc", field_name="tag")
        assert res_odd.valid is False
        assert "even" in (res_odd.error or "")


@pytest.mark.unit
class TestSmilesDomainValidator:
    def test_smiles_validation_catches_invalid_and_dummy_atoms(self):
        spec = FieldValidatorSpec(name="smiles")

        assert validate_field_value(spec, "CCO", field_name="smiles", required=False).valid is True
        assert (
            validate_field_value(spec, "c1ccccc1", field_name="smiles", required=False).valid
            is True
        )
        assert validate_field_value(spec, None, field_name="smiles", required=False).valid is True
        assert validate_field_value(spec, "", field_name="smiles", required=False).valid is True
        # Missing-value sentinel allowed for optional fields by default
        assert validate_field_value(spec, "NaN", field_name="smiles", required=False).valid is True
        # Required field must reject "NaN" and empty strings
        assert validate_field_value(spec, "NaN", field_name="smiles", required=True).valid is False
        assert validate_field_value(spec, "", field_name="smiles", required=True).valid is False

        # Invalid syntax / valence
        res_bad = validate_field_value(spec, "C(C)(C)(C)(C)C", field_name="smiles", required=False)
        assert res_bad.valid is False
        assert "invalid SMILES" in (res_bad.error or "")

        # Unresolved Markush dummy atoms
        for placeholder in ("c1ccc([*:1])cc1", "c1ccc(*)cc1", "c1ccc([1*])cc1"):
            res_ph = validate_field_value(spec, placeholder, field_name="smiles", required=False)
            assert res_ph.valid is False
            assert "placeholder" in (res_ph.error or "").lower()

    def test_smiles_validator_options_dummy_fragments_canonicalize(self):
        allow_dummy = FieldValidatorSpec(name="smiles", params={"allow_dummy_atoms": True})
        assert (
            validate_field_value(allow_dummy, "c1ccc([*:1])cc1", field_name="smiles").valid is True
        )

        no_frags = FieldValidatorSpec(name="smiles", params={"allow_fragments": False})
        assert (
            validate_field_value(no_frags, "CC(=O)[O-].[Na+]", field_name="smiles").valid is False
        )

        canon_spec = FieldValidatorSpec(name="smiles", params={"canonicalize": True})
        res = validate_field_value(canon_spec, "OCC", field_name="smiles")
        assert res.valid is True
        assert res.value == "CCO"

    def test_chemistry_module_is_lazy_loaded(self, monkeypatch):
        monkeypatch.delitem(
            sys.modules, "ae.core.schema.domain_validators.chemistry", raising=False
        )
        cfg = SchemaConfig(
            name="materials_task",
            fields={
                "composition": FieldSpec(
                    type=str,
                    description="Composition",
                    validators=[{"name": "not_regex", "patterns": [r"\bTBD\b"]}],
                )
            },
            compare_fields=["composition"],
        )
        assert cfg.validate() == []
        _, out_model = create_all_models(cfg)
        assert "ae.core.schema.domain_validators.chemistry" not in sys.modules
        assert extract_field_validators(out_model)["composition"][0].name == "not_regex"


@pytest.mark.unit
class TestSchemaConfigAndModelsIntegration:
    def test_schema_hash_backward_compatible_and_sensitive_to_validators(self):
        base = SchemaConfig(
            name="chem",
            fields={"smiles": FieldSpec(type=str, description="SMILES", required=False)},
            compare_fields=["smiles"],
        )
        with_format = SchemaConfig(
            name="chem",
            fields={
                "smiles": FieldSpec(type=str, description="SMILES", required=False, format="smiles")
            },
            compare_fields=["smiles"],
        )
        with_refined = SchemaConfig(
            name="chem",
            fields={
                "smiles": FieldSpec(
                    type=str,
                    description="SMILES",
                    required=False,
                    choices=["CCO", "CCN"],
                    default="CCO",
                    pattern=r"^[A-Za-z0-9]+$",
                )
            },
            compare_fields=["smiles"],
        )
        # Runtime validators and refined constraints do not break agent compatibility hash
        assert base.get_schema_hash() == with_format.get_schema_hash()
        assert base.get_schema_hash() == with_refined.get_schema_hash()

        # Validation hash tracks runtime validators and constraints separately
        assert base.get_validation_hash() != with_format.get_validation_hash()
        assert base.get_validation_hash() != with_refined.get_validation_hash()

        # Schema without format/validators keeps identical canonical hash
        rebuilt = SchemaConfig(
            name="chem",
            fields={
                "smiles": FieldSpec(type=str, description="SMILES", required=False, validators=[])
            },
            compare_fields=["smiles"],
        )
        assert base.get_schema_hash() == rebuilt.get_schema_hash()
        assert base.get_validation_hash() == rebuilt.get_validation_hash()

    def test_yaml_roundtrip_and_validation_checks(self, tmp_path):
        yaml_content = """
name: chem_task
compare_fields:
  - compound_id
float_tolerance: 0.05
fields:
  compound_id:
    type: str
    description: Compound ID
    validators:
      - non_empty
  smiles:
    type: str
    description: Molecule SMILES
    required: false
    format: smiles
    validators:
      - name: not_regex
        patterns:
          - "\\\\[\\\\*:\\\\d+\\\\]"
        on_error: retry
        message: "Unresolved R-group placeholder"
"""
        yaml_path = tmp_path / "schema.yaml"
        yaml_path.write_text(yaml_content, encoding="utf-8")

        loaded = load_schema_from_yaml(yaml_path)
        assert loaded.validate() == []
        assert loaded.fields["smiles"].format == "smiles"
        eff = loaded.fields["smiles"].get_effective_validators()
        assert [v.name for v in eff] == ["smiles", "not_regex"]

        saved_path = tmp_path / "saved.yaml"
        save_schema_to_yaml(loaded, saved_path)
        reloaded = load_schema_from_yaml(saved_path)
        assert reloaded.fields["smiles"].format == "smiles"
        assert [v.name for v in reloaded.fields["smiles"].get_effective_validators()] == [
            "smiles",
            "not_regex",
        ]

    def test_schema_validate_catches_bad_validator_configs(self):
        bad_fmt = SchemaConfig(
            name="bad_fmt",
            fields={"x": FieldSpec(type=str, description="X", format="nonexistent_format")},
            compare_fields=["x"],
        )
        assert any("unknown format validator" in e for e in bad_fmt.validate())

        bad_nullify = SchemaConfig(
            name="bad_nullify",
            fields={
                "x": FieldSpec(
                    type=str,
                    description="X",
                    required=True,
                    validators=[{"name": "non_empty", "on_error": "nullify"}],
                )
            },
            compare_fields=["x"],
        )
        assert any("on_error='nullify'" in e for e in bad_nullify.validate())

    def test_json_schema_clean_for_gemini_and_row_converter_unblocked(self):
        cfg = SchemaConfig(
            name="chem_gemini",
            fields={
                "compound_id": FieldSpec(type=str, description="ID"),
                "smiles": FieldSpec(
                    type=str, description="SMILES", required=False, format="smiles"
                ),
            },
            compare_fields=["compound_id"],
        )
        rec_model, out_model = create_all_models(cfg)

        # JSON schema must remain clean for Gemini types.Schema
        schema_json = out_model.model_json_schema()
        from google.genai import _transformers, types

        processed = dict(schema_json)
        _transformers.process_schema(processed, None)
        assert types.Schema.model_validate(processed) is not None

        constraints = extract_schema_field_constraints(out_model)
        assert constraints["smiles"]["validators"] == ["smiles"]

        # Ground Truth row_converter must not drop rows due to extraction-time validators
        converter = create_row_converter(cfg, rec_model)
        row = pd.Series({"compound_id": "1a", "smiles": "LEGACY_OR_DIRTY_SMILES"})
        rec = converter(row)
        assert rec is not None
        assert rec.smiles == "LEGACY_OR_DIRTY_SMILES"

    def test_validate_smiles_canonicalize_matches_benzimidazole_tautomers_and_preserves_chirality(
        self,
    ):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        pred_8a = "O=[N+]([O-])c1ccc2[nH]c(-c3ccc(Nc4nc(-c5ccccc5)nc5ccccc45)cc3)nc2c1"
        gt_8a = "O=N(=O)C1=CC=C2N=C(NC2=C1)C=3C=CC(=CC3)NC=4N=C(N=C5C=CC=CC54)C=6C=CC=CC6"
        res_p = validate_smiles(pred_8a, canonicalize=True)
        res_g = validate_smiles(gt_8a, canonicalize=True)
        assert res_p.valid and res_g.valid
        assert res_p.value == res_g.value

        chiral_a = "c1ccc(Cn2c(C3=NN(c4ccccc4)[C@H](c4ccccc4)C3)nc3ccccc32)cc1"
        chiral_b = "c1ccc(Cn2c(C3=NN(c4ccccc4)[C@@H](c4ccccc4)C3)nc3ccccc32)cc1"
        assert (
            validate_smiles(chiral_a, canonicalize=True).value
            != validate_smiles(chiral_b, canonicalize=True).value
        )

    def test_smiles_isomeric_flag_and_compare_contract(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles
        from ae.core.schema.validators import (
            compare_field_values_via_validator,
            supports_value_comparison,
        )

        # isomeric=False strips E/Z and R/S during canonicalization
        ez_e = "C/C=C/C"
        ez_z = "C/C=C\\C"
        ez_flat = "CC=CC"
        assert validate_smiles(ez_e, canonicalize=True, isomeric=False).value == ez_flat
        assert validate_smiles(ez_z, canonicalize=True, isomeric=False).value == ez_flat

        spec_default = FieldValidatorSpec(name="smiles")
        assert supports_value_comparison(spec_default) is True

        # 2D match when one side has unassigned E/Z or R/S -> (True, None)
        assert compare_field_values_via_validator(spec_default, ez_flat, ez_e) == (True, None)
        assert compare_field_values_via_validator(spec_default, "CC(O)CC", "C[C@H](O)CC") == (
            True,
            None,
        )

        # Explicit stereo conflict -> (False, "stereo_diff")
        assert compare_field_values_via_validator(spec_default, ez_e, ez_z) == (
            False,
            "stereo_diff",
        )
        assert compare_field_values_via_validator(spec_default, "C[C@H](O)CC", "C[C@@H](O)CC") == (
            False,
            "stereo_diff",
        )

        # ignore_unassigned_stereo=False rejects missing stereo on one side
        spec_strict = FieldValidatorSpec(name="smiles", params={"ignore_unassigned_stereo": False})
        assert compare_field_values_via_validator(spec_strict, ez_flat, ez_e) == (
            False,
            "stereo_diff",
        )

        # isomeric=False treats (E) vs (Z) as equivalent
        spec_flat = FieldValidatorSpec(name="smiles", params={"isomeric": False})
        assert compare_field_values_via_validator(spec_flat, ez_e, ez_z) == (True, None)

        # Invalid SMILES -> (False, "invalid_smiles")
        assert compare_field_values_via_validator(spec_default, "NOT_A_SMILES", ez_e) == (
            False,
            "invalid_smiles",
        )

    def test_compare_field_values_canonicalize_fallback(self):
        from ae.core.schema.validators import (
            compare_field_values_via_validator,
            supports_value_comparison,
        )

        def upper_canon(val: str, canonicalize: bool = False, **_: object) -> FieldValidationResult:
            if not isinstance(val, str) or not val.strip():
                return FieldValidationResult(valid=False, value=val, error="empty")
            return FieldValidationResult(
                valid=True, value=val.strip().upper() if canonicalize else val
            )

        register_field_validator("upper_canon_test", upper_canon)
        try:
            spec = FieldValidatorSpec(name="upper_canon_test")
            assert supports_value_comparison(spec) is True
            assert compare_field_values_via_validator(spec, "abc", " ABC ") == (True, None)
            assert compare_field_values_via_validator(spec, "abc", "xyz") == (
                False,
                "canonical_mismatch",
            )
            assert compare_field_values_via_validator(spec, 123, "abc") == (False, "invalid_value")
        finally:
            unregister_field_validator("upper_canon_test")


@pytest.mark.unit
class TestUnitNumericQuantityAndComputeValidators:
    def test_unit_validator_pint_equivalence_and_rejection(self):
        pytest.importorskip("pint")
        from ae.core.schema.validators import (
            compare_field_values_via_validator,
            has_field_validator,
            supports_value_comparison,
        )

        assert has_field_validator("unit") is True
        spec = FieldValidatorSpec(name="unit")
        assert supports_value_comparison(spec) is True

        for u in ("µg/mL", "µg mL-1", "ug mL^-1", "µg·mL⁻¹", "µM", "uM", "mg/L"):
            assert validate_field_value(spec, u, field_name="target_units").valid is True

        assert (
            validate_field_value(spec, "not_a_unit_xyz", field_name="target_units").valid is False
        )
        assert validate_field_value(spec, "123", field_name="target_units").valid is False

        assert compare_field_values_via_validator(spec, "µg mL-1", "µg/mL") == (True, None)
        assert compare_field_values_via_validator(spec, "ug/mL", "µg/mL") == (True, None)
        assert compare_field_values_via_validator(spec, "uM", "µM") == (True, None)
        assert compare_field_values_via_validator(spec, "mg/L", "µg/mL") == (True, None)
        # Incompatible dimensionality -> deterministic False
        assert compare_field_values_via_validator(spec, "µM", "µg/mL") == (
            False,
            "incompatible_units",
        )
        # Compatible dimensionality with scale diff -> None (defer to coupled judge)
        assert compare_field_values_via_validator(spec, "mM", "µM") == (None, None)

        dim_spec = FieldValidatorSpec(name="unit", params={"expected_unit": "µg/mL"})
        assert validate_field_value(dim_spec, "mg/L", field_name="target_units").valid is True
        assert validate_field_value(dim_spec, "µM", field_name="target_units").valid is False

    def test_numeric_quantity_decimal_comma_std_interval_and_inequalities(self):
        from ae.core.schema.validators import (
            compare_field_values_via_validator,
            has_field_validator,
            supports_value_comparison,
        )

        assert has_field_validator("numeric_quantity") is True
        spec = FieldValidatorSpec(name="numeric_quantity")
        assert supports_value_comparison(spec) is True

        for val in ("19,1", "12.5 ± 0.4", "10–25", "> 128", "< 0.5", "≥ 64"):
            assert validate_field_value(spec, val, field_name="target_value").valid is True

        assert validate_field_value(spec, "10–5", field_name="target_value").valid is False
        assert (
            validate_field_value(spec, "N/A", field_name="target_value", required=True).valid
            is False
        )

        assert compare_field_values_via_validator(spec, "19,1", "19.1") == (True, None)
        assert compare_field_values_via_validator(spec, "12,50 ± 0,40", "12.5 ± 0.4") == (
            True,
            None,
        )
        assert compare_field_values_via_validator(spec, "10–25", "10-25") == (True, None)
        # Inequality must NOT equal bare number
        assert compare_field_values_via_validator(spec, "> 128", "128") == (
            False,
            "relation_mismatch",
        )
        assert compare_field_values_via_validator(spec, "> 128", ">128") == (True, None)

    def test_compute_validators_simpleeval_invariants_and_security(self, tmp_path):
        pytest.importorskip("simpleeval")
        from ae.core.schema.quantity_validators import validate_record_compute_validators
        from ae.core.schema.validators import has_field_validator

        assert has_field_validator("compute_validators") is True

        # Cross-column invariant: pMIC = -log10(MIC_M)
        specs = [
            {
                "name": "compute_validators",
                "expression": "abs(pMIC - (-log10(MIC * 1e-6))) < 0.05",
                "message": "pMIC inconsistent with MIC (µM)",
            },
            {
                "name": "compute_validators",
                "expression": "MIC > 0 and MIC <= 10000",
            },
        ]
        good_rec = {"MIC": "10", "pMIC": "5.0"}
        bad_rec = {"MIC": "10", "pMIC": "3.0"}
        assert all(r.valid for r in validate_record_compute_validators(good_rec, specs))
        bad_res = validate_record_compute_validators(bad_rec, specs)
        assert bad_res[0].valid is False
        assert "pMIC inconsistent" in (bad_res[0].error or "")
        assert bad_res[1].valid is True

        # Security: unsafe expressions must fail validation and never execute
        for payload in (
            "__import__('os').system('echo pwned')",
            "().__class__.__bases__[0].__subclasses__()",
            "open('/etc/passwd').read()",
            "10 ** 100000",
        ):
            bad_spec = FieldValidatorSpec(
                name="compute_validators",
                params={"expression": payload},
            )
            res = validate_field_value(bad_spec, "10", field_name="target_value")
            assert res.valid is False

        # YAML roundtrip of compute_validators on SchemaConfig
        yaml_content = """
name: chem_compute
compare_fields:
  - target_value
float_tolerance: 0.05
fields:
  target_value:
    type: str
    description: MIC value
    validators:
      - numeric_quantity
  pMIC:
    type: str
    description: pMIC value
    required: false
compute_validators:
  - name: compute_validators
    expression: "abs(pMIC - (-log10(target_value * 1e-6))) < 0.05"
"""
        ypath = tmp_path / "compute_schema.yaml"
        ypath.write_text(yaml_content, encoding="utf-8")
        cfg = load_schema_from_yaml(ypath)
        assert cfg.validate() == []
        assert len(cfg.compute_validators) == 1

    def test_tautomer_enumerator_toggle(self):
        pytest.importorskip("rdkit")
        from ae.core.schema.validators import compare_field_values_via_validator

        # 2-hydroxypyridine vs 2-pyridone tautomers
        enol = "Oc1ccccn1"
        keto = "O=c1cccc[nH]1"
        spec_taut_on = FieldValidatorSpec(
            name="smiles", params={"canonicalize_tautomers": True}
        )
        spec_taut_off = FieldValidatorSpec(
            name="smiles", params={"canonicalize_tautomers": False}
        )
        assert compare_field_values_via_validator(spec_taut_on, enol, keto) == (True, None)
        assert compare_field_values_via_validator(spec_taut_off, enol, keto) == (
            False,
            "topology_mismatch",
        )

    def test_thousands_separator_european_decimal_and_escalation(self):
        from ae.core.schema.quantity_validators import (
            compare_numeric_quantity_values,
            compare_unit_values,
            parse_numeric_quantity,
            validate_record_compute_validators,
        )

        # Thousands separator vs decimal comma vs mixed European/US
        # Auto mode (thousands_sep=None): ambiguous single comma + 3 digits ("1,000", "1,250")
        # escalates
        assert parse_numeric_quantity("1,250")[0] is None
        assert parse_numeric_quantity("1,000")[0] is None
        assert compare_numeric_quantity_values("1,250", "1.25") == (None, None)
        assert compare_numeric_quantity_values("1,000", "1000") == (None, None)
        assert compare_numeric_quantity_values("1,000", "1.0") == (None, None)

        # Explicit thousands_sep=False preserves European decimal comma parsing
        assert parse_numeric_quantity("1,250", thousands_sep=False)[0].value == 1.25
        assert parse_numeric_quantity("1,000", thousands_sep=False)[0].value == 1.0
        assert compare_numeric_quantity_values("1,250", "1.25", thousands_sep=False) == (True, None)
        assert compare_numeric_quantity_values("1,250", "1250", thousands_sep=False) == (
            False,
            "numeric_mismatch",
        )
        assert compare_numeric_quantity_values("1,000", "1.0", thousands_sep=False) == (True, None)

        # Explicit thousands_sep=True parses US grouping and rejects malformed "1,23.45"
        assert parse_numeric_quantity("1,250", thousands_sep=True)[0].value == 1250.0
        assert parse_numeric_quantity("1,000", thousands_sep=True)[0].value == 1000.0
        assert parse_numeric_quantity("1,23.45", thousands_sep=True)[0] is None
        assert parse_numeric_quantity("1,23.45")[0] is None
        assert compare_numeric_quantity_values("1,000", "1000", thousands_sep=True) == (True, None)

        # Unambiguous European / US formats work in auto mode
        assert parse_numeric_quantity("1,000,000")[0].value == 1000000.0
        assert parse_numeric_quantity("19,1")[0].value == 19.1
        assert parse_numeric_quantity("0,001")[0].value == 0.001
        assert parse_numeric_quantity("1.500,25")[0].value == 1500.25
        assert parse_numeric_quantity("1,500.25")[0].value == 1500.25
        assert parse_numeric_quantity("1,250.5")[0].value == 1250.5
        assert compare_numeric_quantity_values("1.500,25", "1500.25") == (True, None)

        # Scientific notation is now parsed; % and non-standard formats still escalate
        assert compare_numeric_quantity_values("1.5 × 10⁻³", "0.0015") == (True, None)
        assert compare_numeric_quantity_values("50%", "0.5") == (None, None)
        assert compare_numeric_quantity_values("10 (SD 2)", "10 ± 2") == (None, None)

        # Pint offset temperature units & unparseable domain units
        pytest.importorskip("pint")
        assert compare_unit_values("°C", "degC") == (True, None)
        assert compare_unit_values("°C", "K") == (None, None)
        assert compare_unit_values("°C", "K", strict_scale=True) == (False, "unit_scale_mismatch")
        assert compare_unit_values("IU/mL", "U/mL") == (None, None)
        assert compare_unit_values("CFU/mL", "cells/mL") == (None, None)

        # Compute validators preserve columns named value/val/x and safely handle None/inequalities
        pytest.importorskip("simpleeval")
        col_specs = [
            {"name": "compute_validators", "expression": "value > 0 and val == 2 and x == 5"},
        ]
        assert (
            validate_record_compute_validators({"value": "10", "val": "2", "x": "5"}, col_specs)[
                0
            ].valid
            is True
        )
        assert (
            validate_record_compute_validators({"value": "-1", "val": "2", "x": "5"}, col_specs)[
                0
            ].valid
            is False
        )

        ineq_specs = [
            {"name": "compute_validators", "expression": "MIC > 0 and MIC <= 10000"},
        ]
        for rec in ({"MIC": None}, {"MIC": ""}, {"MIC": ">4"}, {"MIC": "0.5 ± 0.1"}):
            assert validate_record_compute_validators(rec, ineq_specs)[0].valid is True

    def test_pint_whitelist_mcg_and_multislash(self):
        pytest.importorskip("pint")
        from ae.core.schema.quantity_validators import compare_unit_values

        spec = FieldValidatorSpec(name="unit")
        # Non-unit codes like C18, F1, K2 must be rejected
        for code in ("C18", "F1", "K2", "N2", "A2"):
            assert validate_field_value(spec, code, field_name="unit").valid is False

        # Known dimensional units with implicit positive exponents and mcg/multi-slash work
        for u in (
            "cm2",
            "m2",
            "m/s2",
            "W/m2",
            "N/mm2",
            "mcg/mL",
            "mg/kg/day",
            "mcg/kg/day",
            "mg/m2/day",
        ):
            assert validate_field_value(spec, u, field_name="unit").valid is True

        assert compare_unit_values("mcg/mL", "µg/mL") == (True, None)
        assert compare_unit_values("mg/kg/day", "mg/(kg*day)") == (True, None)

    def test_numeric_quantity_zero_abs_tol_and_leading_dot_ranges(self):
        from ae.core.schema.quantity_validators import (
            compare_numeric_quantity_values,
            parse_numeric_quantity,
        )

        # abs_tol=0.0 prevents false matches for small magnitudes near 0 or 1e-13
        assert compare_numeric_quantity_values("1e-13", "5e-13") == (False, "numeric_mismatch")
        assert compare_numeric_quantity_values("1e-14", "0") == (False, "numeric_mismatch")
        assert compare_numeric_quantity_values("0", "0.0") == (True, None)

        # Leading-dot decimals in ranges
        parsed_range, err = parse_numeric_quantity(".5-1.0")
        assert err is None and parsed_range is not None
        assert parsed_range.kind == "range"
        assert parsed_range.low == 0.5 and parsed_range.high == 1.0

        parsed_bracket, err_b = parse_numeric_quantity("[.25, .75]")
        assert err_b is None and parsed_bracket is not None
        assert parsed_bracket.low == 0.25 and parsed_bracket.high == 0.75

        spec = FieldValidatorSpec(name="numeric_quantity")
        assert validate_field_value(spec, ".5-1.0", field_name="target_value").valid is True

    def test_compute_when_ast_validation_garbage_rejection_and_sanity_wiring(self):
        pytest.importorskip("simpleeval")
        from ae.core.schema.quantity_validators import validate_record_compute_validators
        from ae.extraction.sanity import (
            StructuredOutputSanityError,
            validate_output_field_validators,
            validate_structured_output_sanity,
        )

        # 1. validate_spec checks AST of 'when'
        bad_when_cfg = SchemaConfig(
            name="bad_when",
            fields={"mic": FieldSpec(type=str, description="MIC")},
            compare_fields=["mic"],
            compute_validators=[
                {
                    "name": "compute_validators",
                    "expression": "mic > 0",
                    "when": "__import__('os').system('echo x')",
                }
            ],
        )
        assert any("'when'" in err and "forbidden" in err for err in bad_when_cfg.validate())

        empty_when_cfg = SchemaConfig(
            name="empty_when",
            fields={"mic": FieldSpec(type=str, description="MIC")},
            compare_fields=["mic"],
            compute_validators=[
                {"name": "compute_validators", "expression": "mic > 0", "when": "   "}
            ],
        )
        assert any("'when'" in err for err in empty_when_cfg.validate())

        # 2. Unparseable garbage strings fail instead of silently passing via TypeError catch
        specs = [{"name": "compute_validators", "expression": "MIC > 0 and pMIC > 0"}]
        assert (
            validate_record_compute_validators({"MIC": "garbage", "pMIC": "5"}, specs)[0].valid
            is False
        )
        assert (
            validate_record_compute_validators({"MIC": None, "pMIC": "bad"}, specs)[0].valid
            is False
        )

        cond_specs = [{"name": "compute_validators", "expression": "unit == 'mg/mL' and MIC > 0"}]
        assert (
            validate_record_compute_validators({"unit": "mg/mL", "MIC": None}, cond_specs)[0].valid
            is True
        )
        assert (
            validate_record_compute_validators({"unit": "mg/mL", "MIC": "bad"}, cond_specs)[0].valid
            is False
        )

        # 3. Schema-level compute_validators execute during sanity validation
        cfg = SchemaConfig(
            name="wired_compute",
            fields={
                "mic": FieldSpec(type=str, description="MIC"),
                "pmic": FieldSpec(type=str, description="pMIC"),
            },
            compare_fields=["mic"],
            compute_validators=[
                {
                    "name": "compute_validators",
                    "expression": "abs(pmic - (-log10(mic * 1e-6))) < 0.05",
                    "when": "mic > 0 and pmic > 0",
                    "message": "pMIC inconsistent with MIC",
                }
            ],
        )
        assert cfg.validate() == []
        rec_model, out_model = create_all_models(cfg)

        good_out = out_model(records=[rec_model(mic="10", pmic="5.0")])
        assert validate_output_field_validators(good_out, output_model=out_model) is good_out
        assert (
            validate_structured_output_sanity(
                good_out,
                document_text="MIC 10, pMIC 5.0",
                output_model=out_model,
            )
            is good_out
        )

        bad_out = out_model(
            records=[
                rec_model(mic="10", pmic="5.0"),
                rec_model(mic="10", pmic="3.0"),
            ]
        )
        with pytest.raises(StructuredOutputSanityError) as exc_info:
            validate_structured_output_sanity(
                bad_out,
                document_text="MIC 10, pMIC 3.0",
                output_model=out_model,
            )
        assert exc_info.value.failed_record_indices == [1]
        assert "pMIC inconsistent with MIC" in str(exc_info.value)

    def test_pint_case_insensitive_mcg_ppb_and_bare_temp_escalation(self):
        pytest.importorskip("pint")
        from ae.core.schema.quantity_validators import compare_unit_values

        spec = FieldValidatorSpec(name="unit")
        assert validate_field_value(spec, "MCG/mL", field_name="unit").valid is True
        assert compare_unit_values("MCG/mL", "µg/mL") == (True, None)
        assert validate_field_value(spec, "ppb", field_name="unit").valid is True
        assert compare_unit_values("ppb", "ppm") == (None, None)

        # Bare C / F vs temperature units escalate to judge instead of hard False (Coulomb / Farad)
        assert compare_unit_values("C", "°C") == (None, None)
        assert compare_unit_values("°C", "C") == (None, None)
        assert compare_unit_values("F", "°F") == (None, None)
        assert compare_unit_values("C", "K") == (None, None)
        assert compare_unit_values("C", "µg/mL") == (False, "incompatible_units")

    def test_simpleeval_no_lex_string_compare_and_conjunct_safety_and_pow_dos(self):
        pytest.importorskip("simpleeval")
        from ae.core.schema.quantity_validators import validate_record_compute_validators

        # 1. Lexicographic comparison on non-scalar quantity strings must skip (not evaluate as
        # string order)
        range_specs = [{"name": "compute_validators", "expression": "low <= high"}]
        assert (
            validate_record_compute_validators({"low": "20 ± 1", "high": "5 ± 1"}, range_specs)[
                0
            ].valid
            is True
        )
        assert (
            validate_record_compute_validators({"low": "9 ± 1", "high": "10 ± 1"}, range_specs)[
                0
            ].valid
            is True
        )
        assert (
            validate_record_compute_validators({"low": ">10", "high": ">2"}, range_specs)[0].valid
            is True
        )
        assert (
            validate_record_compute_validators({"low": "20", "high": "5"}, range_specs)[0].valid
            is False
        )
        assert (
            validate_record_compute_validators({"low": "garbage", "high": "other"}, range_specs)[
                0
            ].valid
            is False
        )

        # 2. And-conjunction must not swallow False conjunct when another conjunct has None
        and_specs = [{"name": "compute_validators", "expression": "max_val > mic and mic > 0"}]
        assert (
            validate_record_compute_validators({"mic": "-5", "max_val": None}, and_specs)[0].valid
            is False
        )
        assert (
            validate_record_compute_validators({"mic": "5", "max_val": None}, and_specs)[0].valid
            is True
        )
        assert (
            validate_record_compute_validators({"mic": "bad", "max_val": None}, and_specs)[0].valid
            is False
        )

        # 3. Nested exponentiation DoS must be blocked by bit-length guard
        pow_specs = [{"name": "compute_validators", "expression": "(9 ** 999) ** 999 > 0"}]
        res_pow = validate_record_compute_validators({"mic": "1"}, pow_specs)[0]
        assert res_pow.valid is False
        assert (
            "bit-length" in (res_pow.error or "").lower()
            or "limit" in (res_pow.error or "").lower()
        )

    def test_scientific_notation_percent_and_extended_units(self):
        from ae.core.schema.quantity_validators import (
            compare_numeric_quantity_values,
            parse_numeric_quantity,
            validate_numeric_quantity,
        )

        # × 10^n, * 10^n, superscripts, and decimal comma in mantissa
        for expr, expected in (
            ("1.5 × 10⁻³", 0.0015),
            ("2×10⁵", 200000.0),
            ("1.2 * 10^4", 12000.0),
            ("1.5 · 10^+3", 1500.0),
            ("1,5 × 10⁻³", 0.0015),
            ("10^-2", 0.01),
        ):
            parsed, err = parse_numeric_quantity(expr)
            assert err is None and parsed is not None
            assert parsed.value == pytest.approx(expected)
            assert validate_numeric_quantity(expr).valid is True

        # Overflow scientific exponent is safely rejected
        assert parse_numeric_quantity("1.5 × 10^10000")[0] is None
        assert validate_numeric_quantity("1.5 × 10^10000").valid is False

        # Percentage quantities parse cleanly while preserving 50% vs 0.5 escalation
        p_pct, err_pct = parse_numeric_quantity("> 50%")
        assert err_pct is None and p_pct is not None
        assert p_pct.relation == ">" and p_pct.value == 50.0 and p_pct.unit_suffix == "%"
        assert parse_numeric_quantity("10-20%")[0].unit_suffix == "%"
        assert parse_numeric_quantity("50 ± 5%")[0].unit_suffix == "%"
        assert compare_numeric_quantity_values("50%", "50.0%") == (True, None)
        assert compare_numeric_quantity_values("50%", "0.5") == (None, None)
        assert compare_numeric_quantity_values("50%", "50") == (None, None)

        # decimal_separator propagation via FieldSpec -> get_effective_validators
        import tempfile

        from ae.core.schema import (
            FieldSpec,
            SchemaConfig,
            create_all_models,
            create_row_converter,
            load_schema_from_yaml,
            save_schema_to_yaml,
        )

        cfg = SchemaConfig(
            name="eu_qty",
            fields={
                "conc": FieldSpec(
                    type=float,
                    description="Concentration",
                    decimal_separator=",",
                    thousands_sep=False,
                ),
                "ic50": FieldSpec(
                    type=str,
                    description="IC50",
                    decimal_separator=",",
                    thousands_sep=False,
                    validators=["numeric_quantity"],
                ),
            },
            compare_fields=["conc", "ic50"],
        )
        eff = cfg.fields["ic50"].get_effective_validators()
        assert eff[0].params["thousands_sep"] is False

        with tempfile.TemporaryDirectory() as td:
            yml = f"{td}/eu.yaml"
            save_schema_to_yaml(cfg, yml)
            reloaded = load_schema_from_yaml(yml)
            assert reloaded.fields["conc"].decimal_separator == ","
            assert reloaded.fields["conc"].thousands_sep is False

        rec_model, _ = create_all_models(cfg)
        conv = create_row_converter(cfg, rec_model)
        rec = conv({"conc": "19,125", "ic50": "1.500,25"})
        assert rec is not None and rec.conc == pytest.approx(19.125)
        assert validate_field_value(eff[0], "1,250", field_name="ic50").valid is True

        # Extended Pint units
        pytest.importorskip("pint")
        unit_spec = FieldValidatorSpec(name="unit")
        for valid_unit in ("%", "lgK", "logK", "lg K", "CFU/mL", "IU/mL"):
            assert validate_field_value(unit_spec, valid_unit, field_name="unit").valid is True
        for bad_unit in ("not_a_unit_xyz", "C18"):
            assert validate_field_value(unit_spec, bad_unit, field_name="unit").valid is False

    def test_coordination_smiles_and_lazy_inchi_inchikey(self, monkeypatch):
        from ae.core.schema.validators import (
            DEFAULT_VALIDATOR_REGISTRY,
            compare_field_values_via_validator,
        )

        pytest.importorskip("rdkit")
        monkeypatch.delitem(
            sys.modules, "ae.core.schema.domain_validators.chemistry", raising=False
        )

        # Registry knows inchi/inchikey/inchi_key without eagerly importing chemistry
        assert DEFAULT_VALIDATOR_REGISTRY.has("inchi")
        assert DEFAULT_VALIDATOR_REGISTRY.has("inchikey")
        assert DEFAULT_VALIDATOR_REGISTRY.has("inchi_key")
        assert "ae.core.schema.domain_validators.chemistry" not in sys.modules

        # Default SMILES rejects coordination complexes & pentavalent carbon
        default_smiles = FieldValidatorSpec(name="smiles")
        assert validate_field_value(default_smiles, "C#O->[Fe]", field_name="smiles").valid is False
        assert (
            validate_field_value(default_smiles, "C(C)(C)(C)(C)C", field_name="smiles").valid
            is False
        )

        # Opt-in coordination mode accepts metal/dative complexes + metallocenes,
        # while STILL rejecting invalid organic valence
        coord_smiles = FieldValidatorSpec(
            name="smiles",
            params={"allow_coordination_complexes": True, "canonicalize": True},
        )
        for smi in (
            "C#O->[Fe]",
            "[C-]#[O+]->[Fe](<-[C-]#[O+])",
            "c1cc2c3c4c1[Fe]2345678c9c5c6c7c89",
            "O=C([O-])CN(CCN(CC(=O)[O-])CC(=O)[O-])CC(=O)[O-].[Gd+3]",
        ):
            res = validate_field_value(coord_smiles, smi, field_name="smiles")
            assert res.valid is True, f"Expected {smi!r} to validate, got {res.error}"

        bad_org = validate_field_value(coord_smiles, "C(C)(C)(C)(C)C", field_name="smiles")
        assert bad_org.valid is False

        # TautomerEnumerator is skipped on metal graphs (no metal-ligand corruption)
        from rdkit import Chem

        from ae.core.schema.domain_validators.chemistry import _is_coordination_mol

        fe_mol = Chem.MolFromSmiles("Oc1ccccn1.[Fe+2]")
        assert fe_mol is not None and _is_coordination_mol(fe_mol) is True
        res_fe = validate_field_value(coord_smiles, "Oc1ccccn1.[Fe+2]", field_name="smiles")
        assert res_fe.valid is True and "Fe" in res_fe.value

        assert compare_field_values_via_validator(
            coord_smiles, "C#O->[Fe]", "[Fe]<-O#C"
        ) == (True, None)

        # Lazy InChI validation rejects malformed H-count and validates real InChI
        inchi_spec = FieldValidatorSpec(name="inchi", params={"canonicalize": True})
        ethanol_inchi = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3"
        bad_h_inchi = "InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H4"
        assert validate_field_value(inchi_spec, ethanol_inchi, field_name="inchi").valid is True
        assert validate_field_value(inchi_spec, bad_h_inchi, field_name="inchi").valid is False
        assert validate_field_value(inchi_spec, "not_an_inchi", field_name="inchi").valid is False
        assert compare_field_values_via_validator(
            inchi_spec, ethanol_inchi, ethanol_inchi
        ) == (True, None)

        # Lazy InChIKey validation (14-10-1)
        ik_spec = FieldValidatorSpec(name="inchikey")
        ik_alias = FieldValidatorSpec(name="inchi_key")
        valid_ik = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
        assert validate_field_value(ik_spec, valid_ik, field_name="ik").valid is True
        assert validate_field_value(ik_alias, valid_ik, field_name="ik").valid is True
        assert validate_field_value(ik_spec, valid_ik.lower(), field_name="ik").valid is False
        assert validate_field_value(ik_spec, "BAD-KEY", field_name="ik").valid is False
        assert compare_field_values_via_validator(
            ik_spec, valid_ik, "LFQSCWFLJHTTHZ-UHFFFAOYSA-P"
        ) == (False, "inchikey_mismatch")
        assert compare_field_values_via_validator(
            FieldValidatorSpec(name="inchikey", params={"connectivity_only": True}),
            valid_ik,
            "LFQSCWFLJHTTHZ-UHFFFAOYSA-P",
        ) == (True, None)

        # Multi-fragment metal + invalid organic valence must be rejected,
        # while valid metal + valid salt/counterion mixtures pass.
        bad_mix = validate_field_value(
            coord_smiles, "[Fe+2].C(C)(C)(C)(C)C", field_name="smiles"
        )
        assert bad_mix.valid is False
        assert validate_field_value(
            coord_smiles, "[Fe+2].CC(=O)[O-]", field_name="smiles"
        ).valid is True
        assert validate_field_value(
            coord_smiles,
            "[Fe]123456789(<-c%10c1c2c3c4%10)<-c1c5c6c7c8c91.F[P-](F)(F)(F)(F)F",
            field_name="smiles",
        ).valid is True

    def test_scientific_notation_caret_with_unicode_superscript(self):
        from ae.core.schema.quantity_validators import (
            compare_numeric_quantity_values,
            parse_numeric_quantity,
            validate_numeric_quantity,
        )

        for expr, expected in (
            ("1.5 × 10^⁻³", 0.0015),
            ("1.5 × 10^(⁻³)", 0.0015),
            ("10^⁻³", 0.001),
            ("2.5 * 10^⁺⁴", 25000.0),
        ):
            parsed, err = parse_numeric_quantity(expr)
            assert err is None and parsed is not None
            assert parsed.value == pytest.approx(expected)
            assert validate_numeric_quantity(expr).valid is True
        assert compare_numeric_quantity_values("1.5 × 10^⁻³", "0.0015") == (True, None)

    def test_labeled_relation_and_negative_lgk_quantities(self):
        from ae.core.schema.quantity_validators import (
            parse_numeric_quantity,
            validate_numeric_quantity,
        )

        for expr, expected_rel, expected_val in (
            ("lgK = -1.5", "=", -1.5),
            ("lg K = −1.5", "=", -1.5),
            ("pKa < 4.5", "<", 4.5),
        ):
            parsed, err = parse_numeric_quantity(expr)
            assert err is None and parsed is not None
            assert parsed.relation == expected_rel
            assert parsed.value == pytest.approx(expected_val)
            assert validate_numeric_quantity(expr).valid is True

        assert validate_numeric_quantity("lgK = abc").valid is False
        assert validate_numeric_quantity("lgK = -1.5", allow_inequality=True).valid is True
        assert validate_numeric_quantity("lgK < -1.5", allow_inequality=False).valid is False

    def test_compute_when_guard_skips_on_none_and_non_scalar_values(self):
        """BUG-013: when-guard returning non-scalar/None must skip invariant (should_run=False)."""
        pytest.importorskip("simpleeval")
        from ae.core.schema.quantity_validators import validate_compute_expression

        for temp_val in (None, "", ">50", "10 ± 3"):
            res = validate_compute_expression(
                80,
                when="temperature > 100",
                expression="yield_pct < 50",
                record={"temperature": temp_val, "yield_pct": 80},
            )
            assert res.valid is True, (
                f"Expected valid=True when temperature={temp_val!r}, got {res}"
            )

        # Compound when with And/Or
        res_and = validate_compute_expression(
            80,
            when="temperature > 100 and pressure > 1",
            expression="yield_pct < 50",
            record={"temperature": None, "pressure": 5, "yield_pct": 80},
        )
        assert res_and.valid is True

        res_or = validate_compute_expression(
            80,
            when="temperature > 100 or pressure > 1",
            expression="yield_pct < 50",
            record={"temperature": None, "pressure": 5, "yield_pct": 80},
        )
        assert res_or.valid is False

        # When condition actually holds -> invariant must still enforce failure
        res_enforced = validate_compute_expression(
            80,
            when="temperature > 100",
            expression="yield_pct < 50",
            record={"temperature": 150, "yield_pct": 80},
        )
        assert res_enforced.valid is False

        # Garbage string in numeric when-guard must still error cleanly (valid=False)
        res_garbage = validate_compute_expression(
            80,
            when="temperature > 100",
            expression="yield_pct < 50",
            record={"temperature": "not_a_number", "yield_pct": 80},
        )
        assert res_garbage.valid is False

    def test_bug050_compute_rejects_bitwise_shift_dos(self):
        """BUG-050: bitwise shift/bitwise operators are rejected to prevent memory/CPU DoS."""
        pytest.importorskip("simpleeval")
        from ae.core.schema.quantity_validators import (
            evaluate_compute_expression,
            validate_compute_syntax,
        )

        for expr in ("1 << 1000000", "1 >> 2", "1 | 2", "1 & 2", "1 ^ 2", "~1"):
            assert validate_compute_syntax(expr) is not None
            with pytest.raises(ValueError):
                evaluate_compute_expression(expr, {})



@pytest.mark.unit
class TestSmilesEnvironmentDemetallation:
    MAG3 = "O=C(O)C[N]1C(=O)C[N]2C(=O)C[N]3C(=O)C[S][Tc-]132=[O]"
    MAG3_LIGAND = "O=C(O)C[N-]C(=O)C[N-]C(=O)C[N-]C(=O)C[S-].[O-2]"
    COMPLEX_4A = "CC1=N(O)[Tc](=O)(N(O)=C1C(C)(C)N1CC(C)(C)CN(C2(C)C)[Tc]=O)(N2)1"
    NHC_RE = (
        "Cc1c(C)n(C)[c](=[Re+](=[O])(=[O])"
        "(=[c]2n(C)c(C)c(C)n2C)(=[c]2n(C)c(C)c(C)n2C)"
        "=[c]2n(C)c(C)c(C)n2C)n1C"
    )

    def test_environment_overwrites_value_even_without_canonicalize_and_isomeric(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        res = validate_smiles(
            self.MAG3,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "Environment", "metal": "Tc"},
        )
        assert res.valid is True
        assert res.value == self.MAG3_LIGAND
        assert res.value != self.MAG3

    def test_ligand_and_record_none_are_unchanged(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        ligand_res = validate_smiles(
            self.MAG3,
            canonicalize=False,
            demetallate_environment=True,
            record={"SMILES_type": "ligand", "metal": "Tc"},
        )
        assert ligand_res.valid is True
        assert ligand_res.value == self.MAG3

        no_record = validate_smiles(
            self.MAG3,
            canonicalize=False,
            demetallate_environment=True,
            record=None,
        )
        assert no_record.valid is True
        assert no_record.value == self.MAG3

        not_env_default = validate_smiles(
            self.MAG3,
            canonicalize=False,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert not_env_default.valid is True
        assert not_env_default.value == self.MAG3

    def test_basemodel_and_dict_records_behave_identically(self):
        from pydantic import BaseModel

        from ae.core.schema.domain_validators.chemistry import validate_smiles

        class EnvRecord(BaseModel):
            SMILES_type: str = "environment"
            metal: str | None = "Tc"

        res_model = validate_smiles(
            self.MAG3,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record=EnvRecord(),
        )
        res_dict = validate_smiles(
            self.MAG3,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert res_model.valid and res_dict.valid
        assert res_model.value == res_dict.value == self.MAG3_LIGAND

    def test_demetallation_cache_does_not_leak_between_modes(self):
        from ae.core.schema.domain_validators.chemistry import (
            _canonicalize_smiles_cached,
            validate_smiles,
        )

        _canonicalize_smiles_cached.cache_clear()
        env_res = validate_smiles(
            self.MAG3,
            canonicalize=True,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert env_res.valid and env_res.value == self.MAG3_LIGAND

        plain_res = validate_smiles(
            self.MAG3,
            canonicalize=True,
            isomeric=False,
            demetallate_environment=False,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert plain_res.valid is True
        assert plain_res.value != env_res.value
        assert "Tc" in plain_res.value

    def test_ambiguous_environment_fails_and_triggers_sanity_retry(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles
        from ae.extraction.sanity import (
            StructuredOutputSanityError,
            validate_output_field_validators,
        )

        res = validate_smiles(
            self.COMPLEX_4A,
            canonicalize=True,
            demetallate_environment=True,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert res.valid is False
        assert res.value == self.COMPLEX_4A
        error_text = (res.error or "").lower()
        assert "metal-free" in error_text
        assert "do not repeat" in error_text
        assert "tc" in self.COMPLEX_4A.lower()

        cfg = SchemaConfig(
            name="env_demetallation_retry",
            fields={
                "SMILES": FieldSpec(
                    type=str,
                    description="Metal-free environment or ligand SMILES",
                    required=False,
                    validators=[
                        {
                            "name": "smiles",
                            "params": {
                                "demetallate_environment": True,
                                "smiles_type_field": "SMILES_type",
                                "metal_field": "metal",
                                "canonicalize": True,
                                "isomeric": False,
                            },
                            "on_error": "retry",
                        }
                    ],
                ),
                "SMILES_type": FieldSpec(
                    type=str, description="SMILES type", required=False
                ),
                "metal": FieldSpec(type=str, description="Metal", required=False),
            },
            compare_fields=["SMILES"],
        )
        rec_model, out_model = create_all_models(cfg)
        bad_out = out_model(
            records=[
                rec_model(
                    SMILES=self.COMPLEX_4A,
                    SMILES_type="environment",
                    metal="Tc",
                )
            ]
        )
        with pytest.raises(StructuredOutputSanityError) as exc_info:
            validate_output_field_validators(bad_out, output_model=out_model)
        assert "metal-free" in str(exc_info.value).lower()

    @pytest.mark.parametrize(
        ("complex_smiles", "params", "expected"),
        [
            (
                "c1ccccn1->[Ga+3](Cl)(Cl)Cl",
                {},
                "[Cl-].[Cl-].[Cl-].c1ccncc1",
            ),
            (
                "[O-]1c2ccccc2-c2ccccn2[Ga+2]1",
                {},
                "[O-]c1ccccc1-c1ccccn1",
            ),
            (
                "[O-]1c2ccccc2-c2ccccn2[Ga+2]1",
                {"x_donor_protonation": "protonate"},
                "Oc1ccccc1-c1ccccn1",
            ),
            (
                "c1ccccn1->[Ga+3](Cl)(Cl)Cl",
                {"strip_inorganic_fragments": True},
                "c1ccncc1",
            ),
            (
                "O=C([O-])C.[Cl-].[Ga+3]",
                {
                    "x_donor_protonation": "protonate",
                    "strip_inorganic_fragments": True,
                },
                "CC(=O)O",
            ),
        ],
    )
    def test_environment_demetallation_policy_params_through_validator(
        self, complex_smiles, params, expected
    ):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        res = validate_smiles(
            complex_smiles,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment", "metal": "Ga"},
            **params,
        )
        assert res.valid is True, res.error
        assert res.value == expected

    def test_environment_demetallation_policy_cache_is_independent(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        complex_smiles = "[O-]1c2ccccc2-c2ccccn2[Ga+2]1"
        preserve = validate_smiles(
            complex_smiles,
            canonicalize=True,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment", "metal": "Ga"},
        )
        protonate = validate_smiles(
            complex_smiles,
            canonicalize=True,
            isomeric=False,
            demetallate_environment=True,
            x_donor_protonation="protonate",
            record={"SMILES_type": "environment", "metal": "Ga"},
        )
        assert preserve.valid is True, preserve.error
        assert protonate.valid is True, protonate.error
        assert preserve.value == "[O-]c1ccccc1-c1ccccn1"
        assert protonate.value == "Oc1ccccc1-c1ccccn1"

    @pytest.mark.parametrize(
        ("smiles", "expected"),
        [
            (
                "CCOCC[PH]1(CCOCC)CC[PH](CCOCC)(CCOCC)[Tc+]12(=[O])(=[O])"
                "[PH](CCOCC)(CCOCC)CC[PH]2(CCOCC)CCOCC",
                "CCOCCP(CCOCC)CCP(CCOCC)CCOCC."
                "CCOCCP(CCOCC)CCP(CCOCC)CCOCC.[O-2].[O-2]",
            ),
            (
                "[O+]#[C-]->[Tc+]12(<-[C-]#[O+])(<-[C-]#[O+])"
                "[SH]3CC[SH]1CC[SH]2CC3",
                "C1CSCCSCCS1.[C-]#[O+].[C-]#[O+].[C-]#[O+]",
            ),
            (
                "CC1=[N+]([O-])[Tc]23(=[O])[N](CC(C)(C)C[N]2C(C)(C)C(C)=[N+]3O)"
                "C1(C)C",
                "CC(=N[O-])C(C)(C)[N-]CC(C)(C)C[N-]C(C)(C)C(C)=NO.[O-2]",
            ),
            (
                "COc1ccccc1N1CCN(CC[N+]23CC[S][Tc-]24(=[O])[S]CC[N]4C(=O)C3)CC1",
                "COc1ccccc1N1CCN(CCN(CC[S-])CC(=O)[N-]CC[S-])CC1.[O-2]",
            ),
            (
                "CN1C2CCC1C(COC(=O)CC[S+]1CC[S+](C)[Tc]1(C#[O+])(C#[O+])(C#[O+])Cl)"
                "C(c1ccc(F)cc1)C2",
                "CSCCSCCC(=O)OCC1C(c2ccc(F)cc2)CC2CCC1N2C."
                "[C-]#[O+].[C-]#[O+].[C-]#[O+].[Cl-]",
            ),
            (
                "[O+]#C[*:1](C#[O+])(C#[O+])[c-]1cccc1",
                "[C-]#[O+].[C-]#[O+].[C-]#[O+].c1cc[cH-]c1",
            ),
            (
                "COC(=O)[C@@H]1[C@@H](c2ccc(-c3ccc[c]3[Re]"
                "(<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+])cc2)"
                "C[C@@H]2CC[C@@H]1N2C",
                "COC(=O)C1C(c2ccc(-c3ccc[cH-]3)cc2)CC2CCC1N2C."
                "[C-]#[O+].[C-]#[O+].[C-]#[O+]",
            ),
        ],
    )
    def test_environment_examples_demetallate_through_validator(self, smiles, expected):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        res = validate_smiles(
            smiles,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment"},
        )
        assert res.valid is True
        assert res.value == expected

    def test_metal_field_none_preserves_sodium_salt_counterions(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        smiles_cases = [
            "O=C(O[Na])C[S][Tc](=[O])([S]CC(=O)O[Na])",
            "C=C(C[S-])[N-]CC(=O)[N-]CC(=O)[N-]CC(=O)[O-].[Na+].[Na+].[O-2]",
        ]
        for smiles in smiles_cases:
            res = validate_smiles(
                smiles,
                canonicalize=False,
                isomeric=False,
                demetallate_environment=True,
                metal_field=None,
                record={"SMILES_type": "environment", "metal": "Tc"},
            )
            assert res.valid is True, res.error
            assert res.value is not None
            assert "Tc" not in res.value
            assert res.value.count("Na") == 2

    def test_metal_field_none_removes_any_metal_center(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        re_complex = (
            "COC(=O)[C@@H]1[C@@H](c2ccc(-c3ccc[c]3[Re]"
            "(<-[C-]#[O+])(<-[C-]#[O+])<-[C-]#[O+])cc2)"
            "C[C@@H]2CC[C@@H]1N2C"
        )
        expected = (
            "COC(=O)C1C(c2ccc(-c3ccc[cH-]3)cc2)CC2CCC1N2C."
            "[C-]#[O+].[C-]#[O+].[C-]#[O+]"
        )
        res = validate_smiles(
            re_complex,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            metal_field=None,
            record={"SMILES_type": "environment", "metal": "Tc"},
        )
        assert res.valid is True
        assert res.value == expected

    def test_environment_negative_markush_and_nhc_are_rejected(self):
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        unresolved_markush = (
            "CN1C2CCC1C(COC(=O)CC[S+]1CC[S+](C)[*:1]1(C#[O+])(C#[O+])"
            "(C#[O+])[*:2])C(c1ccc(F)cc1)C2"
        )
        markush_res = validate_smiles(
            unresolved_markush,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment"},
        )
        assert markush_res.valid is False
        assert markush_res.value == unresolved_markush
        assert "Markush" in (markush_res.error or "")

        nhc_res = validate_smiles(
            self.NHC_RE,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment"},
        )
        assert nhc_res.valid is False
        assert "unsupported_graph" in (nhc_res.error or "")

    def test_environment_postcontrol_rejects_residual_dummy_atoms(self, monkeypatch):
        from ae.core.schema.domain_tools import chemistry as tool_chemistry
        from ae.core.schema.domain_validators.chemistry import validate_smiles

        monkeypatch.setattr(
            tool_chemistry,
            "demetallate_coordination_smiles",
            lambda *_args, **_kwargs: {
                "status": "ok",
                "smiles": "CC[*:1]",
                "removed_metals": [],
                "warnings": [],
                "error": None,
                "candidate_smiles": "CC[*:1]",
            },
        )
        res = validate_smiles(
            "CC[*:1]",
            allow_dummy_atoms=True,
            canonicalize=False,
            isomeric=False,
            demetallate_environment=True,
            record={"SMILES_type": "environment"},
        )
        assert res.valid is False
        assert "dummy" in (res.error or "").lower()


@pytest.mark.unit
def test_parse_smiles_mol_rejects_nonmetal_valence_without_metal_neighbor_coordination():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    bad_cases = (
        "N(C)(C)(C)C",  # neutral N(IV), no metal neighbor (diag run1/2 final C class)
        "C(C)(C)(C)(C)C",  # pentavalent C
    )
    for smi in bad_cases:
        mol, err = _parse_smiles_mol(
            smi,
            allow_dummy_atoms=True,
            allow_coordination_complexes=True,
        )
        assert mol is None, f"Expected {smi!r} to be rejected"
        assert "valence" in (err or "").lower()


@pytest.mark.unit
def test_parse_smiles_mol_accepts_audited_coordination_classes():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    valid_cases = (
        "[C-]#[O+]->[*:1]12(<-[C-]#[O+])(<-[C-]#[O+])<-NC(Cc3c[nH]cn->1c3)C(=O)O2",
        "CC1=N(O)[Tc](=O)(N(O)=C1C(C)(C)N1CC(C)(C)CN(C2(C)C)[Tc]=O)(N2)1",
        "[Fe]123456789(<-c%10c1c2c3c4%10)<-c1c5c6c7c8c91.F[P-](F)(F)(F)(F)F",
        "[O]=[Tc](=[O])(=[O])[O-]",
        "C#O->[Fe]",
        "[Cl-][Ga+2]",
    )
    for smi in valid_cases:
        mol, err = _parse_smiles_mol(
            smi,
            allow_dummy_atoms=True,
            allow_coordination_complexes=True,
        )
        assert mol is not None, f"Expected {smi!r} to validate, got {err}"
        assert err is None


@pytest.mark.unit
def test_parse_smiles_mol_accepts_metal_bound_carbonyl_and_isocyanide_dative_forms():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    valid_cases = (
        "[Tc](<-C#O)(<-C#O)(<-C#O)Cl",
        "[Re](<-C#O)(<-C#O)(<-C#O)(Cl)N",
        "[Tc](<-C#NC)(<-C#NC)(<-C#NC)(<-C#NC)(<-C#NC)C#NC",
        "[*:1](<-C#O)(<-C#O)(<-C#O)Cl",
        "c1cc[cH-]c1",
        "[Tc](c1cc[cH-]c1)(<-[C-]#[O+])(<-[C-]#[O+])Cl",
        "[Cl-][Ga+2]",
    )
    for smi in valid_cases:
        mol, err = _parse_smiles_mol(
            smi,
            allow_dummy_atoms=True,
            allow_coordination_complexes=True,
        )
        assert mol is not None, f"Expected {smi!r} to validate, got {err}"
        assert err is None

    for smi in valid_cases[:3]:
        strict_mol, strict_err = _parse_smiles_mol(
            smi,
            allow_dummy_atoms=True,
            allow_coordination_complexes=False,
        )
        assert strict_mol is None
        assert strict_err


@pytest.mark.unit
@pytest.mark.parametrize("smi", ["C->[*:1]", "N->[*:1]"])
def test_parse_smiles_mol_accepts_dative_dummy_coordination_center(smi):
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    mol, err = _parse_smiles_mol(
        smi,
        allow_dummy_atoms=True,
        allow_coordination_complexes=True,
    )
    assert mol is not None, f"Expected {smi!r} to validate, got {err}"
    assert err is None


@pytest.mark.unit
@pytest.mark.parametrize("allow_dummy_atoms", [False, True])
def test_parse_smiles_mol_rejects_markush_dummy_masking_invalid_valence(
    allow_dummy_atoms,
):
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    smi = "[Tc](=O)Cl.CN(C)(C)(C)[*:1]"
    mol, err = _parse_smiles_mol(
        smi,
        allow_dummy_atoms=allow_dummy_atoms,
        allow_coordination_complexes=True,
    )
    assert mol is None
    assert "valence" in (err or "").lower()


@pytest.mark.unit
def test_parse_smiles_mol_rejects_markush_dummy_inside_coordination_fragment():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    smi = "[Tc](=O)(Cl)CN(C)(C)[*:1]"
    mol, err = _parse_smiles_mol(
        smi,
        allow_dummy_atoms=True,
        allow_coordination_complexes=True,
    )
    assert mol is None
    assert "valence" in (err or "").lower()
    assert "without a metal neighbor" in (err or "").lower()


@pytest.mark.unit
def test_parse_smiles_mol_rejects_peripheral_bad_valence_with_coordinated_triple_donor():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    bad_cases = (
        # Peripheral neutral N(IV) on a coordinated ligand, not bonded to metal.
        "[Tc](<-[C-]#[O+])(Cl)CN(C)(C)C",
        # Neutral C#O whose triple-bond carbon is not attached to the metal.
        "[Tc](<-[C-]#[O+])(Cl)CC#O",
    )
    for smi in bad_cases:
        mol, err = _parse_smiles_mol(
            smi,
            allow_dummy_atoms=True,
            allow_coordination_complexes=True,
        )
        assert mol is None, f"Expected {smi!r} to be rejected"
        assert "valence" in (err or "").lower()
        assert "without a metal neighbor" in (err or "").lower()


@pytest.mark.unit
def test_parse_smiles_mol_reports_organic_fragment_sanitization_error():
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    smi = "[Re](<-C#O).c1cccc1"
    mol, err = _parse_smiles_mol(
        smi,
        allow_dummy_atoms=True,
        allow_coordination_complexes=True,
    )
    assert mol is None
    message = err or ""
    assert "invalid organic fragment in coordination SMILES" in message
    assert "kekul" in message.lower()
    assert "invalid SMILES syntax or valence" not in message
    assert "explicit valence for atom # 2 o" not in message.lower()


@pytest.mark.unit
def test_parse_smiles_mol_reports_raw_meta_sanitization_error(monkeypatch):
    from rdkit import Chem

    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    original_sanitize = Chem.SanitizeMol

    def _sanitize(mol, sanitizeOps=None, *args, **kwargs):
        if sanitizeOps is None:
            return original_sanitize(mol, *args, **kwargs)
        raise ValueError("coordination sanitize boom")

    monkeypatch.setattr(Chem, "SanitizeMol", _sanitize)
    mol, err = _parse_smiles_mol(
        "[Re](<-C#O).C1=CC=CC=C1",
        allow_dummy_atoms=True,
        allow_coordination_complexes=True,
    )
    assert mol is None
    assert err == "coordination SMILES sanitization failed: coordination sanitize boom"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("smi", "allow_coordination_complexes"),
    [
        ("[Re](<-C#O).c1cccc1", False),
        ("C1CC", True),
        ("C1CC", False),
    ],
)
def test_parse_smiles_mol_keeps_generic_error_outside_coordination_fallback(
    smi, allow_coordination_complexes
):
    from ae.core.schema.domain_validators.chemistry import _parse_smiles_mol

    mol, err = _parse_smiles_mol(
        smi,
        allow_dummy_atoms=True,
        allow_coordination_complexes=allow_coordination_complexes,
    )
    assert mol is None
    assert err == f"invalid SMILES syntax or valence: {smi!r}"

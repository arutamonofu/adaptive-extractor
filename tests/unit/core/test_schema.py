
import pytest

from ae.core.schema import (
    FieldSpec,
    SchemaConfig,
    create_experiment_model,
    create_record_model,
    load_schema_from_yaml,
    load_schema_with_models,
    save_schema_to_yaml,
)
from ae.core.schema.loader import (
    _find_project_root,
    _parse_row_converter,
)


@pytest.mark.unit
class TestFieldSpec:
    """Tests for FieldSpec dataclass creation, constraints, and Pydantic conversion."""

    def test_field_spec_creation_and_constraints(self):
        # Minimal string spec
        spec = FieldSpec(type=str, description="Test field")
        assert spec.type is str
        assert spec.required is True

        # Optional with default
        spec_opt = FieldSpec(type=float, description="Opt", required=False, default=0.0)
        assert spec_opt.required is False
        assert spec_opt.default == 0.0

        # Choices and validation errors for invalid constraints
        with pytest.raises(ValueError, match="choices can only be used with str type"):
            FieldSpec(type=float, description="Val", choices=[1.0, 2.0])

        with pytest.raises(ValueError, match="pattern can only be used with str type"):
            FieldSpec(type=int, description="Val", pattern=r"\d+")

        with pytest.raises(ValueError, match="min_value can only be used with numeric types"):
            FieldSpec(type=str, description="Val", min_value=0)

    def test_to_pydantic_field(self):
        spec = FieldSpec(type=str, description="Test", choices=["A", "B"])
        field = spec.to_pydantic_field()
        assert field.description == "Test"
        assert field.json_schema_extra is None

        # Generated JSON schema must emit standard 'enum' without non-standard 'choices'
        cfg = SchemaConfig(
            name="test_enum_schema",
            fields={"cat": spec},
            compare_fields=["cat"],
        )
        from ae.core.schema.dynamic_models import create_output_model
        rec_model = create_record_model(cfg)
        out_model = create_output_model(cfg, rec_model)
        schema_json = out_model.model_json_schema()
        cat_prop = schema_json["$defs"]["Record"]["properties"]["cat"]
        assert cat_prop["enum"] == ["A", "B"]
        assert "choices" not in cat_prop

        from google.genai import _transformers, types
        processed = dict(schema_json)
        _transformers.process_schema(processed, None)
        validated = types.Schema.model_validate(processed)
        assert validated is not None

        # FieldSpec without description does not populate description in Pydantic Field
        spec_no_desc = FieldSpec(type=str)
        assert spec_no_desc.description == ""
        field_no_desc = spec_no_desc.to_pydantic_field()
        assert field_no_desc.description is None


@pytest.mark.unit
class TestRowConverterConfig:
    """Tests for RowConverterConfig parsing and validation."""

    def test_parse_row_converter(self):
        config = _parse_row_converter({"formula": ["formula", "name"], "activity": "activity"})
        assert config.mapping["formula"] == ["formula", "name"]
        assert config.mapping["activity"] == ["activity"]

    def test_get_column_names_uppercase_fallback_and_explicit_mapping_priority(self):
        from ae.core.schema.config import RowConverterConfig

        config = RowConverterConfig()
        assert config.get_column_names("SMILES") == ["SMILES", "smiles"]
        assert config.get_column_names("SMILES_type") == ["SMILES_type", "smiles_type"]
        assert config.get_column_names("smiles") == ["smiles"]

        mapped = RowConverterConfig(
            mapping={"SMILES": ["custom_smiles"], "smiles": ["mapped_lower"]}
        )
        assert mapped.get_column_names("SMILES") == ["custom_smiles"]
        assert mapped.get_column_names("smiles") == ["mapped_lower"]

    def test_ground_truth_loader_reads_uppercase_fields_from_lowercased_csv(self, tmp_path):
        import pandas as pd

        from ae.core.schema.config import RowConverterConfig  # noqa: F401
        from ae.core.schema.dynamic_models import create_all_models, create_row_converter
        from ae.core.storage import load_ground_truth

        cfg = SchemaConfig(
            name="chelate_upper_fields",
            fields={
                "SMILES": FieldSpec(type=str, required=False),
                "SMILES_type": FieldSpec(type=str, required=False),
                "metal": FieldSpec(type=str, required=False),
            },
            compare_fields=["SMILES", "SMILES_type", "metal"],
        )
        record_model, _ = create_all_models(cfg)
        converter = create_row_converter(cfg, record_model)

        csv_path = tmp_path / "gt.csv"
        pd.DataFrame(
            [
                {
                    "pdf": "doc1.pdf",
                    "SMILES": "CCO",
                    "SMILES_type": "ligand",
                    "metal": "Ga",
                }
            ]
        ).to_csv(csv_path, index=False)

        gt = load_ground_truth(csv_path, converter)
        assert list(gt.keys()) == ["doc1"]
        rec = gt["doc1"][0]
        assert rec.SMILES == "CCO"
        assert rec.SMILES_type == "ligand"
        assert rec.metal == "Ga"


@pytest.mark.unit
class TestSchemaConfig:
    """Tests for SchemaConfig properties and validation."""

    def test_schema_config_validation(self, tmp_path):
        instruction_file = tmp_path / "instruction.txt"
        instruction_file.write_text("Test instruction")

        fields = {
            "formula": FieldSpec(type=str, description="Formula"),
            "ph": FieldSpec(type=float, description="pH", required=False),
        }

        # Valid config
        config = SchemaConfig(
            name="test_task",
            experiment_fields=fields,
            compare_fields=["formula"],
            float_tolerance=0.05,
            instruction_file=str(instruction_file),
        )
        assert config.name == "test_task"
        assert len(config.validate()) == 0

        # Compare field not in fields raises ValueError on post-init
        with pytest.raises(ValueError, match="not found in (fields|experiment_fields)"):
            SchemaConfig(
                name="invalid",
                experiment_fields=fields,
                compare_fields=["nonexistent"],
                float_tolerance=0.05,
            )


@pytest.mark.unit
class TestSchemaLoaderAndSaver:
    """Tests for YAML loader and saver roundtrip and root path resolution."""

    def test_load_and_save_task_yaml(self, tmp_path):
        yaml_content = """
name: test_yaml_task
compare_fields:
  - formula
float_tolerance: 0.10
fields:
  formula:
    type: str
    description: Chemical formula
  activity:
    type: str
    description: Catalytic activity
    choices:
      - peroxidase
      - oxidase
row_converter:
  formula:
    - formula
    - name
"""
        yaml_path = tmp_path / "task.yaml"
        yaml_path.write_text(yaml_content)

        # Load with models
        config, experiment_model, output_model = load_schema_with_models(yaml_path)
        assert config.name == "test_yaml_task"
        assert experiment_model.__name__ == "Record"
        assert output_model.__name__ == "ExtractionOutput"
        assert config.row_converter.mapping["formula"] == ["formula", "name"]

        # Roundtrip save and reload
        save_path = tmp_path / "saved_task.yaml"
        save_schema_to_yaml(config, save_path)
        assert save_path.exists()

        reloaded = load_schema_from_yaml(save_path)
        assert reloaded.name == "test_yaml_task"
        assert reloaded.float_tolerance == 0.10

    def test_find_project_root(self, tmp_path):
        project_root = tmp_path / "project"
        project_root.mkdir()
        (project_root / "pyproject.toml").write_text("[tool.poetry]")

        tasks_dir = project_root / "src" / "tasks"
        tasks_dir.mkdir(parents=True)

        root = _find_project_root(tasks_dir / "task.yaml")
        assert root == project_root


@pytest.mark.unit
class TestDynamicModelValidation:
    """Tests for Pydantic dynamic model generation, string coercion, and type casting."""

    def test_string_field_coercion(self):
        config = SchemaConfig(
            name="test_coercion",
            experiment_fields={
                "formula": FieldSpec(type=str, description="Formula", required=True),
                "length": FieldSpec(type=str, description="Length in nm", required=False),
                "active": FieldSpec(type=str, description="Active status", required=False),
            },
            compare_fields=["formula"],
            float_tolerance=0.05,
        )
        ExperimentModel = create_experiment_model(config)

        # Coerce numeric types to string
        exp = ExperimentModel(formula="Fe3O4", length=12.0, active=True)
        assert exp.length == "12"
        assert exp.active == "true"

        # Pass ranges and strings directly
        exp2 = ExperimentModel(formula="CuO", length="10-15", active="false")
        assert exp2.length == "10-15"
        assert exp2.active == "false"

    def test_float_field_no_string_coercion(self):
        config = SchemaConfig(
            name="test_float",
            experiment_fields={
                "formula": FieldSpec(type=str, description="Formula", required=True),
                "km": FieldSpec(type=float, description="Km value", required=False),
            },
            compare_fields=["formula"],
            float_tolerance=0.05,
        )
        ExperimentModel = create_experiment_model(config)

        exp = ExperimentModel(formula="Fe3O4", km=1.502)
        assert isinstance(exp.km, float)
        assert exp.km == 1.502

        # Convert string representation of float to float
        exp2 = ExperimentModel(formula="Fe3O4", km="0.065")
        assert isinstance(exp2.km, float)
        assert exp2.km == 0.065

    def test_string_field_default_and_whitespace_coercion(self) -> None:
        (
            "Test that string fields with default values handle None, empty strings, and "
            "whitespace."
        )
        config = SchemaConfig(
            name="test_defaults",
            experiment_fields={
                "target_relation": FieldSpec(
                    type=str,
                    default="=",
                    required=False,
                ),
                "target_value": FieldSpec(
                    type=str,
                    required=False,
                ),
            },
            compare_fields=["target_relation"],
        )
        model = create_record_model(config)

        # Omitted field should take default
        rec1 = model()
        assert rec1.target_relation == "="

        # None should be coerced to default
        rec2 = model(target_relation=None)
        assert rec2.target_relation == "="

        # Empty string should be coerced to default
        rec3 = model(target_relation="")
        assert rec3.target_relation == "="

        # Whitespace should be trimmed
        rec4 = model(target_relation=" = ")
        assert rec4.target_relation == "="

        # Explicit non-default value should be preserved (with whitespace trimmed)
        rec5 = model(target_relation=" > ")
        assert rec5.target_relation == ">"

        # Field without default should still accept None
        rec6 = model(target_value=None)
        assert rec6.target_value is None

        # Field without default trims whitespace when string provided
        rec7 = model(target_value="  12.5  ")
        assert rec7.target_value == "12.5"

    def test_save_and_load_preserves_all_constraints(self, tmp_path):
        from ae.core.schema.dynamic_models import (
            create_all_models,
            extract_schema_field_constraints,
        )

        cfg = SchemaConfig(
            name="full_constraints",
            fields={
                "rel": FieldSpec(
                    type=str,
                    description="Relation operator",
                    required=False,
                    default="=",
                    choices=["=", ">", "<"],
                ),
                "code": FieldSpec(
                    type=str,
                    description="Compound code",
                    pattern=r"^[A-Za-z0-9_-]+$",
                ),
                "score": FieldSpec(
                    type=float,
                    description="Score",
                    min_value=0.0,
                    max_value=100.0,
                ),
            },
            compare_fields=["rel", "code"],
        )
        assert cfg.validate() == []

        yaml_path = tmp_path / "constraints.yaml"
        save_schema_to_yaml(cfg, yaml_path)
        reloaded = load_schema_from_yaml(yaml_path)

        assert reloaded.fields["rel"].choices == ["=", ">", "<"]
        assert reloaded.fields["rel"].default == "="
        assert reloaded.fields["code"].pattern == r"^[A-Za-z0-9_-]+$"
        assert reloaded.fields["score"].min_value == 0.0
        assert reloaded.fields["score"].max_value == 100.0

        _, out_model = create_all_models(reloaded)
        extracted = extract_schema_field_constraints(out_model)
        assert extracted["rel"]["enum"] == ["=", ">", "<"]
        assert extracted["rel"]["default"] == "="
        assert extracted["code"]["pattern"] == r"^[A-Za-z0-9_-]+$"
        assert extracted["score"]["minimum"] == 0.0
        assert extracted["score"]["maximum"] == 100.0

    def test_validate_rejects_default_outside_choices(self):
        cfg = SchemaConfig(
            name="bad_default",
            fields={
                "rel": FieldSpec(
                    type=str,
                    description="Relation",
                    required=False,
                    default="!=",
                    choices=["=", ">", "<"],
                )
            },
            compare_fields=["rel"],
        )
        errors = cfg.validate()
        assert any("must be one of choices" in e for e in errors)

    def test_row_converter_accepts_dict_and_series_with_missing_values(self):
        import pandas as pd

        from ae.core.schema.dynamic_models import create_all_models, create_row_converter

        cfg = SchemaConfig(
            name="dict_series_test",
            fields={
                "compound_id": FieldSpec(type=str, required=False),
                "target_value": FieldSpec(type=str, required=False),
                "score": FieldSpec(type=float, required=False),
            },
            compare_fields=["compound_id", "target_value"],
        )
        record_model, _ = create_all_models(cfg)
        converter = create_row_converter(cfg, record_model)

        rec_from_dict = converter({"compound_id": "1a", "target_value": "", "score": float("nan")})
        assert rec_from_dict is not None
        assert rec_from_dict.compound_id == "1a"
        assert rec_from_dict.target_value is None
        assert rec_from_dict.score is None

        rec_literal = converter({"compound_id": "N/A", "target_value": None, "score": None})
        assert rec_literal is not None
        assert rec_literal.compound_id == "N/A"
        assert rec_literal.target_value is None

        rec_from_series = converter(
            pd.Series({"compound_id": "2b", "target_value": "12.5", "score": 3.5})
        )
        assert rec_from_series is not None
        assert rec_from_series.compound_id == "2b"
        assert rec_from_series.target_value == "12.5"
        assert rec_from_series.score == 3.5

    def test_config_schema_yaml_hashes_and_m1_schema_extensions(self, tmp_path):
        from typing import Any

        from ae.core.schema import (
            VISUAL_DOMAIN_PRESETS,
            VisualDomainProfileConfig,
            create_all_models,
            create_row_converter,
            resolve_visual_domain_profile,
        )

        # 1. Production config/schema.yaml hashes remain strictly invariant
        prod_cfg = load_schema_from_yaml("config/datasets/benzimidazole_antibiotics/schema.yaml")
        assert prod_cfg.get_schema_hash() == "671c8a3bda5c"
        assert prod_cfg.get_validation_hash() == "054f1f8076d2"

        # 2. VisualDomainProfileConfig, dedup_key_fields, unit_pairs, decimal/sub_fields round-trip
        assert "coordination_complexes" in VISUAL_DOMAIN_PRESETS
        resolved_prof = resolve_visual_domain_profile("coordination_complexes")
        assert resolved_prof is not None and resolved_prof.allow_coordination_complexes is True

        sub_fields = {
            "ligand_name": FieldSpec(type=str, description="Ligand name"),
            "denticity": FieldSpec(type=int, description="Denticity", required=False),
        }
        rich_cfg = SchemaConfig(
            name="rich_m1_schema",
            fields={
                "compound_id": FieldSpec(type=str, description="Compound ID"),
                "tags": FieldSpec(type="list[str]", description="Tags", required=False),
                "values": FieldSpec(
                    type="list[float]",
                    description="Values",
                    required=False,
                    decimal_separator=",",
                    thousands_sep=False,
                ),
                "counts": FieldSpec(type="list[int]", description="Counts", required=False),
                "ligands": FieldSpec(
                    type="list[SubRecord]",
                    description="Ligands",
                    required=False,
                    sub_fields=sub_fields,
                ),
                "primary_ligand": FieldSpec(
                    type="SubRecord",
                    description="Primary ligand",
                    required=False,
                    sub_fields=sub_fields,
                ),
                "conditions": FieldSpec(
                    type="dict[str, float]",
                    description="Condition map",
                    required=False,
                ),
                "labels": FieldSpec(
                    type="dict[str, str]",
                    description="Label map",
                    required=False,
                ),
                "meta": FieldSpec(
                    type="dict[str, Any]",
                    description="Metadata map",
                    required=False,
                ),
                "conc": FieldSpec(
                    type=float,
                    description="Concentration",
                    required=False,
                    decimal_separator=",",
                    thousands_sep=False,
                ),
                "conc_unit": FieldSpec(type=str, description="Concentration unit", required=False),
            },
            compare_fields=["compound_id", "conc"],
            visual_domain_profile=VisualDomainProfileConfig(
                name="custom_coord",
                enable_ocsr=True,
                enable_rdkit=True,
                allow_coordination_complexes=True,
            ),
            dedup_key_fields=["compound_id", "conc"],
            unit_pairs=[("conc", "conc_unit")],
        )
        assert rich_cfg.validate() == []

        yml_path = tmp_path / "rich_schema.yaml"
        save_schema_to_yaml(rich_cfg, yml_path)
        reloaded = load_schema_from_yaml(yml_path)
        assert reloaded.get_visual_domain_profile().allow_coordination_complexes is True
        assert reloaded.dedup_key_fields == ["compound_id", "conc"]
        assert reloaded.unit_pairs == [("conc", "conc_unit")]
        assert reloaded.fields["conc"].decimal_separator == ","
        assert reloaded.fields["conc"].thousands_sep is False
        assert reloaded.fields["ligands"].sub_fields is not None
        assert "ligand_name" in reloaded.fields["ligands"].sub_fields
        assert reloaded.fields["meta"].type == dict[str, Any]

        # 3. Distinct schema hashes for distinct parameterized types
        h_str = SchemaConfig(
            name="h1",
            fields={"x": FieldSpec(type="list[str]", description="X")},
            compare_fields=["x"],
        ).get_schema_hash()
        h_flt = SchemaConfig(
            name="h1",
            fields={"x": FieldSpec(type="list[float]", description="X")},
            compare_fields=["x"],
        ).get_schema_hash()
        h_sub = SchemaConfig(
            name="h1",
            fields={
                "x": FieldSpec(
                    type="list[SubRecord]",
                    description="X",
                    sub_fields={"k": FieldSpec(type=str, description="K")},
                )
            },
            compare_fields=["x"],
        ).get_schema_hash()
        assert len({h_str, h_flt, h_sub}) == 3

        # 4. Strict error on invalid YAML type spec (no silent fallback to str)
        bad_yaml = tmp_path / "bad_type.yaml"
        bad_yaml.write_text(
            "name: bad\ncompare_fields: [x]\nfields:\n  x:\n"
            "    type: totally_bogus_type\n    description: X\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Unsupported field type"):
            load_schema_from_yaml(bad_yaml)

        # 5. Gemini process_schema + Schema.model_validate + JSON dict coercion + row converter
        rec_model, out_model = create_all_models(reloaded)
        from google.genai._transformers import process_schema
        from google.genai.types import Schema as GenaiSchema

        js = out_model.model_json_schema()
        process_schema(js, None)
        validated_genai = GenaiSchema.model_validate(js)
        assert validated_genai is not None

        # Dict fields accept JSON-stringified payloads (Gemini STRING fallback resilience)
        rec = rec_model(
            compound_id="C1",
            conditions='{"T": 298.15, "pH": 7.4}',
            labels='{"solvent": "DMSO"}',
            conc="19,125",
            ligands=[{"ligand_name": "EDTA", "denticity": 6}],
            primary_ligand={"ligand_name": "H2O", "denticity": 1},
        )
        assert rec.conditions == {"T": 298.15, "pH": 7.4}
        assert rec.labels == {"solvent": "DMSO"}
        assert rec.conc == pytest.approx(19.125)
        assert rec.ligands[0].ligand_name == "EDTA"
        assert rec.primary_ligand.denticity == 1

        converter = create_row_converter(reloaded, rec_model)
        row_rec = converter(
            {
                "compound_id": "C2",
                "tags": '["a", "b"]',
                "values": '["1,5", "2,25"]',
                "counts": "[1, 2]",
                "ligands": '[{"ligand_name": "bipy", "denticity": 2}]',
                "primary_ligand": '{"ligand_name": "Cl"}',
                "conditions": '{"T": 310.0}',
                "labels": '{"state": "aq"}',
                "meta": '{"note": "ok"}',
                "conc": "1.500,25",
                "conc_unit": "mg/mL",
            }
        )
        assert row_rec is not None
        assert row_rec.tags == ["a", "b"]
        assert row_rec.values == [pytest.approx(1.5), pytest.approx(2.25)]
        assert row_rec.counts == [1, 2]
        assert row_rec.ligands[0].ligand_name == "bipy"
        assert row_rec.primary_ligand.ligand_name == "Cl"
        assert row_rec.conditions == {"T": 310.0}
        assert row_rec.conc == pytest.approx(1500.25)

    def test_m1_iteration2_regressions(self, tmp_path):
        from typing import Literal, get_args

        from pydantic import ValidationError

        from ae.core.schema import create_all_models, create_row_converter

        # 1. Recursive get_schema_hash for >1-level nested sub_fields while keeping 1-level stable
        h_1lvl = SchemaConfig(
            name="h1",
            fields={
                "x": FieldSpec(
                    type="list[SubRecord]",
                    description="X",
                    sub_fields={"a": FieldSpec(type=str, description="A")},
                )
            },
            compare_fields=["x"],
        ).get_schema_hash()
        assert h_1lvl == "c55e1453474b"

        h_deep1 = SchemaConfig(
            name="hd1",
            fields={
                "x": FieldSpec(
                    type="list[SubRecord]",
                    description="X",
                    sub_fields={
                        "inner": FieldSpec(
                            type="SubRecord",
                            description="Inner",
                            sub_fields={"k": FieldSpec(type=str, description="K")},
                        )
                    },
                )
            },
            compare_fields=["x"],
        ).get_schema_hash()
        h_deep2 = SchemaConfig(
            name="hd2",
            fields={
                "x": FieldSpec(
                    type="list[SubRecord]",
                    description="X",
                    sub_fields={
                        "inner": FieldSpec(
                            type="SubRecord",
                            description="Inner",
                            sub_fields={
                                "k": FieldSpec(type=float, description="K"),
                                "m": FieldSpec(type=int, description="M"),
                            },
                        )
                    },
                )
            },
            compare_fields=["x"],
        ).get_schema_hash()
        assert h_deep1 != h_deep2

        # 2. Literal["a, b", "c"] preserves commas & typed Literals coerce in row converter
        lit_cfg = SchemaConfig(
            name="lit_reg",
            fields={
                "comma_choice": FieldSpec(
                    type='Literal["a, b", "c"]',
                    description="Comma choice",
                ),
                "int_choice": FieldSpec(
                    type="Literal[1, 2]",
                    description="Int choice",
                ),
                "float_choice": FieldSpec(
                    type="Literal[1.5, 2.5]",
                    description="Float choice",
                    required=False,
                ),
                "bool_choice": FieldSpec(
                    type="Literal[True, False]",
                    description="Bool choice",
                    required=False,
                ),
                "temp": FieldSpec(
                    type=float,
                    description="Localized temperature",
                    decimal_separator=",",
                    thousands_sep=False,
                    required=False,
                ),
            },
            compare_fields=["comma_choice", "int_choice"],
        )
        assert get_args(lit_cfg.fields["comma_choice"].type) == ("a, b", "c")
        assert get_args(lit_cfg.fields["int_choice"].type) == (1, 2)
        assert lit_cfg.fields["comma_choice"].type == Literal["a, b", "c"]

        yaml_path = tmp_path / "lit_reg.yaml"
        save_schema_to_yaml(lit_cfg, yaml_path)
        reloaded = load_schema_from_yaml(yaml_path)
        assert reloaded.get_schema_hash() == lit_cfg.get_schema_hash()
        assert get_args(reloaded.fields["comma_choice"].type) == ("a, b", "c")
        assert get_args(reloaded.fields["int_choice"].type) == (1, 2)

        rec_model, _ = create_all_models(reloaded)
        conv = create_row_converter(reloaded, rec_model)
        row_ok = conv(
            {
                "comma_choice": "a, b",
                "int_choice": "1",
                "float_choice": "1.5",
                "bool_choice": "true",
                "temp": "19,5",
            }
        )
        assert row_ok is not None
        assert row_ok.comma_choice == "a, b"
        assert row_ok.int_choice == 1
        assert row_ok.float_choice == 1.5
        assert row_ok.bool_choice is True
        assert row_ok.temp == pytest.approx(19.5)

        # bool must not coerce to int Literal or localized float
        assert conv({"comma_choice": "a, b", "int_choice": True}) is None
        with pytest.raises(ValidationError):
            rec_model(comma_choice="a, b", int_choice=1, temp=True)

        # 3. SchemaConfig.validate() catches post-init mutations
        mut_cfg = SchemaConfig(
            name="mut_cfg",
            fields={
                "a": FieldSpec(type=str, description="A"),
                "b": FieldSpec(type=str, description="B"),
            },
            compare_fields=["a"],
            visual_domain_profile="generic",
            dedup_key_fields=["a"],
            unit_pairs=[("a", "b")],
        )
        assert mut_cfg.validate() == []
        mut_cfg.visual_domain_profile = "bad_profile"
        mut_cfg.dedup_key_fields = ["missing"]
        mut_cfg.unit_pairs = [("a", "a")]
        errs = mut_cfg.validate()
        assert any("visual_domain_profile" in e for e in errs)
        assert any("dedup_key_fields" in e for e in errs)
        assert any("unit_pairs" in e for e in errs)

    def test_visual_profile_flag_validation_and_unit_pairs_dedup(self):
        from ae.core.schema.config import VisualDomainProfileConfig

        with pytest.raises(ValueError, match="must be a bool"):
            VisualDomainProfileConfig(enable_ocsr="not_a_bool")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="must be a bool"):
            VisualDomainProfileConfig(keep_microscopy=1)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="conflicts with keep_microscopy=False"):
            VisualDomainProfileConfig(default_visual_type="microscopy", keep_microscopy=False)

        dup_cfg = SchemaConfig(
            name="dup_pairs_unit",
            fields={
                "val": FieldSpec(type=str, description="V"),
                "unit": FieldSpec(type=str, description="U"),
                "temp": FieldSpec(type=str, description="T"),
                "temp_unit": FieldSpec(type=str, description="TU"),
            },
            compare_fields=["val", "unit"],
            unit_pairs=[("val", "unit"), ("val", "unit"), ("temp", "temp_unit")],
        )
        assert dup_cfg.unit_pairs == [("val", "unit"), ("temp", "temp_unit")]
        assert dup_cfg.validate() == []

    def test_bug055_convert_scalar_value_rejects_fractional_int_and_non_finite_float(self):
        """BUG-055: _convert_scalar_value rejects 3.7->int and NaN/inf->float."""
        from ae.core.schema.dynamic_models import _convert_scalar_value

        assert _convert_scalar_value(3.0, int, FieldSpec(type="int")) == 3
        with pytest.raises(ValueError):
            _convert_scalar_value(3.7, int, FieldSpec(type="int"))
        for val in ("nan", "inf", "-inf", float("nan"), float("inf")):
            with pytest.raises(ValueError):
                _convert_scalar_value(val, float, FieldSpec(type="float"))


"""YAML loader for schema configurations.

This module provides functions to load SchemaConfig from YAML manifest files,
enabling declarative schema definitions without Python code changes.
"""

import logging
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional, Type

import yaml

from ae.core.evaluation.entities import Record
from ae.core.utils import atomic_write_text

from .config import (
    ExtractionBundle,
    FieldSpec,
    RowConverterConfig,
    SchemaConfig,
    VisualDomainProfileConfig,
    format_field_type,
    normalize_field_type,
    resolve_visual_domain_profile,
)
from .dynamic_models import create_all_models, create_row_converter
from .signature import create_signature
from .tools import serialize_tool_spec
from .validators import serialize_validator_spec

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _find_project_root(start_path: Path) -> Path:
    """Find project root by looking for pyproject.toml.

    Args:
        start_path: Starting path to search from.

    Returns:
        Path to project root directory.
    """
    current = start_path.resolve()

    while current != current.parent:
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent

    # Fallback to start path if not found
    return start_path.parent.parent.parent  # Fallback to reasonable default


def _parse_field_spec(field_name: str, field_data: Dict[str, Any]) -> FieldSpec:
    """Parse FieldSpec from YAML data.

    Args:
        field_name: Name of the field.
        field_data: Dictionary with field specification.

    Returns:
        FieldSpec instance.

    Raises:
        ValueError: If field specification is invalid.
    """
    if not isinstance(field_data, dict):
        raise ValueError(f"Field '{field_name}': expected mapping, got {type(field_data).__name__}")

    type_spec = field_data.get("type", "str")
    try:
        parsed_type = normalize_field_type(type_spec)
    except ValueError as exc:
        raise ValueError(f"Field '{field_name}': {exc}") from exc

    raw_sub_fields = field_data.get("sub_fields", None)
    parsed_sub_fields: Optional[Dict[str, FieldSpec]] = None
    if raw_sub_fields is not None:
        if not isinstance(raw_sub_fields, dict) or not raw_sub_fields:
            raise ValueError(f"Field '{field_name}': sub_fields must be a non-empty mapping")
        parsed_sub_fields = {}
        for sub_name, sub_data in raw_sub_fields.items():
            sub_spec = _parse_field_spec(f"{field_name}.{sub_name}", sub_data)
            sub_spec.field_name = sub_name
            parsed_sub_fields[sub_name] = sub_spec

    return FieldSpec(
        type=parsed_type,
        description=field_data.get("description", ""),
        required=field_data.get("required", True),
        default=field_data.get("default", None),
        choices=field_data.get("choices", None),
        min_value=field_data.get("min_value", None),
        max_value=field_data.get("max_value", None),
        pattern=field_data.get("pattern", None),
        field_name=field_name.split(".")[-1],
        format=field_data.get("format", None),
        validators=field_data.get("validators", []) or [],
        decimal_separator=field_data.get("decimal_separator", None),
        thousands_sep=field_data.get("thousands_sep", None),
        sub_fields=parsed_sub_fields,
    )


def _parse_row_converter(
    converter_data: Dict[str, Any],
) -> RowConverterConfig:
    """Parse RowConverterConfig from YAML data.

    Args:
        converter_data: Dictionary with row converter configuration.

    Returns:
        RowConverterConfig instance.
    """
    mapping = {}

    if isinstance(converter_data, dict):
        for field_name, columns in converter_data.items():
            if isinstance(columns, list):
                mapping[field_name] = columns
            else:
                mapping[field_name] = [columns]

    return RowConverterConfig(mapping=mapping)


def load_schema_from_yaml(
    yaml_path: str | Path,
    instruction_path: Optional[str | Path] = None,
    base_class: Optional[Type[Record]] = None,
) -> SchemaConfig:
    """Load SchemaConfig from a YAML file.

    Reads and parses a YAML manifest file into a SchemaConfig object.
    Validates the configuration and resolves relative paths.

    Args:
        yaml_path: Path to the YAML manifest file.
        instruction_path: Optional path to instruction/prompt text file.
        base_class: Optional base class for record model (default: Record).

    Returns:
        SchemaConfig instance.

    Raises:
        FileNotFoundError: If YAML file not found.
        yaml.YAMLError: If YAML parsing fails.
        ValueError: If configuration is invalid.
    """
    yaml_path = Path(yaml_path)

    if not yaml_path.exists():
        raise FileNotFoundError(f"Schema YAML file not found: {yaml_path}")

    logger.info(f"Loading schema configuration from {yaml_path}")

    # Read and parse YAML
    with open(yaml_path, "r", encoding="utf-8") as f:
        yaml_data = yaml.safe_load(f)

    if not isinstance(yaml_data, dict):
        raise ValueError(f"Invalid YAML format: expected dictionary, got {type(yaml_data)}")

    raw_name = yaml_data.get("name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        raise ValueError("Invalid YAML format: missing or invalid required 'name'")

    # Parse fields
    fields: Dict[str, FieldSpec] = {}
    raw_fields = yaml_data.get("fields")
    fields_data = {} if raw_fields is None else raw_fields
    if not isinstance(fields_data, dict):
        raise ValueError("Invalid YAML format: 'fields' must be a mapping")

    for field_name, field_spec in fields_data.items():
        fields[field_name] = _parse_field_spec(field_name, field_spec)

    # Parse row converter
    row_converter = RowConverterConfig()
    if yaml_data.get("row_converter") is not None:
        row_converter = _parse_row_converter(yaml_data["row_converter"])

    raw_tools = yaml_data.get("tools") or []
    if not isinstance(raw_tools, list):
        raise ValueError("Invalid YAML format: 'tools' must be a list")

    raw_compute_validators = yaml_data.get("compute_validators") or []
    if not isinstance(raw_compute_validators, list):
        raise ValueError("Invalid YAML format: 'compute_validators' must be a list")

    raw_compare_fields = yaml_data.get("compare_fields")
    if raw_compare_fields is None:
        compare_fields = []
    elif isinstance(raw_compare_fields, list):
        compare_fields = raw_compare_fields
    else:
        raise ValueError("Invalid YAML format: 'compare_fields' must be a list")

    raw_float_tolerance = yaml_data.get("float_tolerance")
    if raw_float_tolerance is None:
        float_tolerance = 0.05
    elif isinstance(raw_float_tolerance, bool) or not isinstance(raw_float_tolerance, (int, float)):
        raise ValueError("Invalid YAML format: 'float_tolerance' must be a number")
    else:
        float_tolerance = float(raw_float_tolerance)

    raw_judge_desc = yaml_data.get("judge_field_descriptions", None)
    if raw_judge_desc is not None and not isinstance(raw_judge_desc, dict):
        raise ValueError("Invalid YAML format: 'judge_field_descriptions' must be a mapping")

    raw_instruction_file = (
        str(instruction_path)
        if instruction_path
        else yaml_data.get("instruction_file", None)
    )

    raw_visual_profile = yaml_data.get("visual_domain_profile", None)
    if isinstance(raw_visual_profile, dict):
        raw_visual_profile = resolve_visual_domain_profile(raw_visual_profile)

    raw_dedup_keys = yaml_data.get("dedup_key_fields", None)
    raw_unit_pairs = yaml_data.get("unit_pairs", None)

    # Create SchemaConfig
    config = SchemaConfig(
        name=raw_name,
        fields=fields,
        compare_fields=compare_fields,
        float_tolerance=float_tolerance,
        row_converter=row_converter,
        base_class=base_class,
        instruction_file=raw_instruction_file,
        judge_field_descriptions=raw_judge_desc,
        tools=raw_tools,
        compute_validators=raw_compute_validators,
        visual_domain_profile=raw_visual_profile,
        dedup_key_fields=raw_dedup_keys,
        unit_pairs=raw_unit_pairs,
    )

    logger.info(f"Loaded schema configuration: {config.name}")

    return config


def load_schema_with_models(
    yaml_path: str | Path,
    instruction_path: Optional[str | Path] = None,
    base_class: Optional[Type[Record]] = None,
) -> tuple[SchemaConfig, Type, Type]:
    """Load SchemaConfig and generate models from YAML.

    Convenience function that loads the configuration and creates
    the record and output models.

    Args:
        yaml_path: Path to YAML manifest file.
        instruction_path: Optional path to instruction/prompt text file.
        base_class: Optional base class for record model.

    Returns:
        Tuple of (SchemaConfig, record_model, output_model).
    """
    config = load_schema_from_yaml(
        yaml_path, instruction_path=instruction_path, base_class=base_class
    )

    record_model, output_model = create_all_models(config)

    return config, record_model, output_model


def load_schema_complete(
    yaml_path: str | Path,
    instruction_path: Optional[str | Path] = None,
    base_class: Optional[Type[Record]] = None,
) -> ExtractionBundle:
    """Load complete schema setup from YAML.

    Loads configuration, generates models, signature, and converter.
    Returns a ExtractionBundle with all components needed for a task.

    Args:
        yaml_path: Path to YAML manifest file.
        instruction_path: Optional path to instruction/prompt text file.
        base_class: Optional base class for record model.

    Returns:
        ExtractionBundle containing schema config, models, signature, and converter.
    """
    config, record_model, output_model = load_schema_with_models(
        yaml_path, instruction_path=instruction_path, base_class=base_class
    )

    signature = create_signature(config, record_model, output_model)
    row_converter = create_row_converter(config, record_model)

    return ExtractionBundle(
        config=config,
        record_model=record_model,
        output_model=output_model,
        signature=signature,
        row_converter=row_converter,
    )


def _serialize_field_spec(spec: FieldSpec) -> Dict[str, Any]:
    """Serialize a FieldSpec (including optional sub_fields) into YAML-safe dict."""
    field_dict: Dict[str, Any] = {
        "type": format_field_type(spec.type),
        "description": spec.description,
        "required": spec.required,
    }

    if spec.default is not None:
        field_dict["default"] = spec.default

    if spec.choices:
        field_dict["choices"] = spec.choices

    if spec.min_value is not None:
        field_dict["min_value"] = spec.min_value

    if spec.max_value is not None:
        field_dict["max_value"] = spec.max_value

    if spec.pattern:
        field_dict["pattern"] = spec.pattern

    if spec.format:
        field_dict["format"] = spec.format

    if spec.decimal_separator is not None:
        field_dict["decimal_separator"] = spec.decimal_separator

    if spec.thousands_sep is not None:
        field_dict["thousands_sep"] = spec.thousands_sep

    if spec.validators:
        field_dict["validators"] = [
            serialize_validator_spec(v) for v in spec.validators
        ]

    if spec.sub_fields:
        field_dict["sub_fields"] = {
            sub_name: _serialize_field_spec(sub_spec)
            for sub_name, sub_spec in spec.sub_fields.items()
        }

    return field_dict


def save_schema_to_yaml(
    config: SchemaConfig,
    output_path: str | Path,
) -> Path:
    """Save SchemaConfig to a YAML file.

    Serializes a SchemaConfig object to a YAML manifest file.

    Args:
        config: SchemaConfig to save.
        output_path: Path for output YAML file.

    Returns:
        Path to saved file.
    """
    output_path = Path(output_path)

    # Convert config to dictionary
    yaml_data: Dict[str, Any] = {
        "name": config.name,
        "compare_fields": config.compare_fields,
        "float_tolerance": config.float_tolerance,
    }

    if config.instruction_file is not None:
        yaml_data["instruction_file"] = config.instruction_file

    if config.judge_field_descriptions is not None:
        yaml_data["judge_field_descriptions"] = dict(config.judge_field_descriptions)

    if config.visual_domain_profile is not None:
        if isinstance(config.visual_domain_profile, VisualDomainProfileConfig):
            yaml_data["visual_domain_profile"] = asdict(config.visual_domain_profile)
        else:
            yaml_data["visual_domain_profile"] = config.visual_domain_profile

    if config.dedup_key_fields is not None:
        yaml_data["dedup_key_fields"] = list(config.dedup_key_fields)

    if config.unit_pairs is not None:
        yaml_data["unit_pairs"] = [list(pair) for pair in config.unit_pairs]

    # Add fields
    yaml_data["fields"] = {
        field_name: _serialize_field_spec(spec)
        for field_name, spec in config.fields.items()
    }

    # Add row converter mapping
    if config.row_converter.mapping:
        yaml_data["row_converter"] = config.row_converter.mapping

    # Add declarative extraction tools
    if config.tools:
        yaml_data["tools"] = [serialize_tool_spec(t) for t in config.tools]

    if config.compute_validators:
        yaml_data["compute_validators"] = [
            serialize_validator_spec(v) for v in config.compute_validators
        ]

    # Write YAML atomically
    yaml_text = yaml.dump(yaml_data, allow_unicode=True, default_flow_style=False, sort_keys=False)
    atomic_write_text(output_path, yaml_text)

    logger.info(f"Saved schema configuration to {output_path}")

    return output_path

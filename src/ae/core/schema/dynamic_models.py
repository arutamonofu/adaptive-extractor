"""Dynamic model generation for tasks.

This module provides functions to dynamically generate Pydantic models
from TaskConfig, enabling flexible task definitions without hardcoded models.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import re
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    Optional,
    Type,
    Union,
    get_args,
    get_origin,
)

import pandas
from pydantic import AliasChoices, BaseModel, Field, create_model
from pydantic.functional_validators import BeforeValidator

from ae.core.evaluation.entities import Record

from .config import (
    DICT_SUBRECORD_TYPE_STR,
    LIST_SUBRECORD_TYPE_STR,
    SUBRECORD_TYPE_STR,
    FieldPatternSpec,
    FieldSpec,
    SchemaConfig,
    normalize_field_type,
)
from .normalization import is_missing_value_marker, normalize_missing_value
from .quantity_validators import _parse_decimal_number
from .tools import ExtractionToolSpec, normalize_tool_spec
from .validators import FieldValidatorSpec, normalize_validator_spec

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def _get_python_type(
    type_spec: Union[Type, str, Any],
    *,
    sub_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Convert type specification to Python type annotation."""
    if type_spec == SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("SubRecord type requires a generated sub_model")
        return sub_model
    if type_spec == LIST_SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("list[SubRecord] type requires a generated sub_model")
        return List[sub_model]  # type: ignore[valid-type]
    if type_spec == DICT_SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("dict[str, SubRecord] type requires a generated sub_model")
        return Dict[str, sub_model]  # type: ignore[valid-type]

    normalized = normalize_field_type(type_spec)
    if normalized == SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("SubRecord type requires a generated sub_model")
        return sub_model
    if normalized == LIST_SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("list[SubRecord] type requires a generated sub_model")
        return List[sub_model]  # type: ignore[valid-type]
    if normalized == DICT_SUBRECORD_TYPE_STR:
        if sub_model is None:
            raise ValueError("dict[str, SubRecord] type requires a generated sub_model")
        return Dict[str, sub_model]  # type: ignore[valid-type]
    return normalized


def _create_field_type(
    spec: FieldSpec,
    *,
    sub_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Create the type annotation for a field based on FieldSpec."""
    base_type: Any = _get_python_type(spec.type, sub_model=sub_model)

    # Handle Literal types with choices
    if spec.choices:
        base_type = Literal[tuple(spec.choices)]  # type: ignore[assignment]

    if spec.required or spec.default is not None:
        return base_type
    return Optional[base_type]


def _parse_localized_float(
    value: Any,
    *,
    decimal_separator: Optional[str] = None,
    thousands_sep: Optional[bool] = None,
) -> float:
    """Parse float value supporting optional European decimal commas and thousands settings."""
    if isinstance(value, bool):
        raise ValueError("boolean cannot be coerced to float")
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"non-finite float: {value!r}")
        return fval
    if isinstance(value, str):
        eff_thousands = (
            False
            if (thousands_sep is False or decimal_separator == ",")
            else thousands_sep
        )
        parsed = _parse_decimal_number(
            value,
            thousands_sep=eff_thousands,
            decimal_separator=decimal_separator,
        )
        if parsed is None:
            raise ValueError(f"invalid float value: {value!r}")
        return parsed
    raise ValueError(f"cannot convert {type(value).__name__} to float")


def _make_localized_float_validator(
    decimal_separator: Optional[str],
    thousands_sep: Optional[bool],
):
    def _coerce(v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("Boolean is not a valid float")
        if v is None:
            return None
        if is_missing_value_marker(v):
            return None
        if isinstance(v, str):
            stripped = v.strip()
            try:
                return _parse_localized_float(
                    stripped,
                    decimal_separator=decimal_separator,
                    thousands_sep=thousands_sep,
                )
            except ValueError:
                return v
        return v

    return BeforeValidator(_coerce)


def _make_localized_float_list_validator(
    decimal_separator: Optional[str],
    thousands_sep: Optional[bool],
):
    def _coerce(v: Any) -> Any:
        if not isinstance(v, list):
            return v
        out: List[Any] = []
        for item in v:
            if isinstance(item, bool):
                raise ValueError("Boolean is not a valid float")
            if isinstance(item, str) and item.strip():
                try:
                    out.append(
                        _parse_localized_float(
                            item.strip(),
                            decimal_separator=decimal_separator,
                            thousands_sep=thousands_sep,
                        )
                    )
                    continue
                except ValueError:
                    pass
            out.append(item)
        return out

    return BeforeValidator(_coerce)


def _dict_json_coerce_validator(v: Any) -> Any:
    """Parse JSON object strings into dicts (handles Gemini STRING schema fallback)."""
    if v is None or isinstance(v, dict):
        return v
    if isinstance(v, str):
        stripped = v.strip()
        if not stripped:
            return v
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                parsed = json.loads(stripped)
                if isinstance(parsed, dict):
                    return parsed
            except (ValueError, TypeError):
                try:
                    parsed = ast.literal_eval(stripped)
                    if isinstance(parsed, dict):
                        return parsed
                except (ValueError, SyntaxError):
                    pass
    return v


DictJsonCoerce = BeforeValidator(_dict_json_coerce_validator)


def _normalize_missing_marker_validator(v: Any) -> Any:
    """Canonicalize string/NaN missing-value sentinels to ``None`` before validation."""
    return normalize_missing_value(v)


MissingValueNormalizer = BeforeValidator(_normalize_missing_marker_validator)


def _build_sub_record_model(
    field_name: str,
    sub_fields: Dict[str, FieldSpec],
) -> Type[BaseModel]:
    """Build a nested Pydantic BaseModel for SubRecord / list[SubRecord] / dict[str, SubRecord]."""
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", field_name).strip("_") or "Nested"
    model_name = f"SubRecord_{safe_name}"
    fields_dict: Dict[str, Any] = {}
    for sub_name, sub_spec in sub_fields.items():
        fields_dict[sub_name] = _build_field_entry(f"{field_name}_{sub_name}", sub_spec)
    return create_model(model_name, **fields_dict)  # type: ignore[arg-type]


def _build_field_entry(field_name: str, spec: FieldSpec) -> tuple[Any, Any]:
    """Build (annotation, PydanticField) tuple for a FieldSpec including nested SubRecords."""
    sub_model: Optional[Type[BaseModel]] = None
    if spec.sub_fields:
        sub_model = _build_sub_record_model(field_name, spec.sub_fields)

    field_type = _create_field_type(spec, sub_model=sub_model)
    pydantic_field = spec.to_pydantic_field()

    metadata_items: List[Any] = []
    if not spec.required:
        metadata_items.append(MissingValueNormalizer)
    if spec.type is str or spec.type == "str" or spec.type == "string":
        if spec.default is not None:
            def _make_default_coerce(def_val: Any):
                def _coerce(v: Any) -> Any:
                    if is_missing_value_marker(v):
                        return def_val
                    coerced = _string_coerce_validator(v)
                    if isinstance(coerced, str) and not coerced:
                        return def_val
                    return coerced
                return _coerce

            metadata_items.append(BeforeValidator(_make_default_coerce(spec.default)))
        else:
            metadata_items.append(StringCoerce)
    elif spec.type is float:
        metadata_items.append(
            _make_localized_float_validator(spec.decimal_separator, spec.thousands_sep)
        )
    elif spec.type == list[float] and (
        spec.decimal_separator is not None or spec.thousands_sep is not None
    ):
        metadata_items.append(
            _make_localized_float_list_validator(spec.decimal_separator, spec.thousands_sep)
        )
    elif spec.type is dict or get_origin(spec.type) is dict or spec.type == DICT_SUBRECORD_TYPE_STR:
        metadata_items.append(DictJsonCoerce)

    effective_validators = spec.get_effective_validators()
    if effective_validators:
        metadata_items.extend(effective_validators)
    if spec.pattern:
        metadata_items.append(FieldPatternSpec(pattern=spec.pattern))

    if metadata_items:
        field_type = Annotated[(field_type, *metadata_items)]  # type: ignore[assignment]

    return (field_type, pydantic_field)


def _string_coerce_validator(v: Any) -> Any:
    """Coerce numeric values to strings and trim whitespace.

    This handles the case where LLM returns JSON with numeric values
    (e.g., 12.0, 4.0) but the field is defined as str type in YAML.

    Args:
        v: Value to coerce.

    Returns:
        String representation of the value.
    """
    if v is None:
        return v
    if isinstance(v, bool):
        # Booleans should be converted to "true"/"false" strings
        return str(v).lower()
    if isinstance(v, float):
        # Clean up float representation: 12.0 -> "12", 1.5e-07 -> "1.5e-07"
        if v.is_integer():
            return str(int(v))
        return str(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return v.strip()
    # Already other type - convert to string
    return str(v)


# Reusable validator for str-typed fields
StringCoerce = BeforeValidator(_string_coerce_validator)


def create_record_model(
    schema_config: SchemaConfig,
    base_class: Optional[Type[BaseModel]] = None,
) -> Type[BaseModel]:
    """Dynamically create a Pydantic model for records.

    This function generates a Pydantic model class based on the field
    specifications in SchemaConfig. The generated model includes all fields
    with appropriate types, validation, and descriptions.

    For fields defined as str type, automatic conversion from numeric values
    (int, float) to strings is applied to handle LLM JSON responses.

    Args:
        schema_config: Schema configuration with field specifications.
        base_class: Optional base class (default: Record).

    Returns:
        Dynamically generated Pydantic model class.
    """
    if base_class is None:
        base_class = Record

    fields: Dict[str, Any] = {}

    for field_name, spec in schema_config.fields.items():
        fields[field_name] = _build_field_entry(field_name, spec)

    # Create the dynamic model with fields
    model = create_model("Record", __base__=base_class, **fields)  # type: ignore[arg-type]
    setattr(
        model,
        "__ae_compute_validators__",
        tuple(
            normalize_validator_spec(v)
            for v in (getattr(schema_config, "compute_validators", None) or ())
        ),
    )

    logger.info(f"Created record model with {len(fields)} fields")

    return model


# Backward-compatible alias
create_experiment_model = create_record_model


def create_output_model(
    schema_config: SchemaConfig,
    record_model: Type[BaseModel],
) -> Type[BaseModel]:
    """Dynamically create a Pydantic model for extraction output.

    Creates a wrapper model containing a list of records.

    Args:
        schema_config: Schema configuration.
        record_model: Generated record model.

    Returns:
        Dynamically generated output model class.
    """
    from typing import List

    from pydantic import model_validator

    fields: Dict[str, Any] = {
        "records": (
            List[record_model],  # type: ignore[valid-type]
            Field(default_factory=list, validation_alias=AliasChoices("records", "experiments")),
        )
    }

    class BaseOutput(BaseModel):
        @property
        def experiments(self) -> List[Any]:
            return getattr(self, "records", [])

        @model_validator(mode="before")
        @classmethod
        def normalize_records_input(cls, data: Any) -> Any:
            """Unwrap list representations returned by structured output LLM."""
            if isinstance(data, list):
                if len(data) == 1 and isinstance(data[0], dict) and "records" in data[0]:
                    return data[0]
                if all(isinstance(x, dict) and "records" not in x for x in data):
                    return {"records": data}
            return data

    model = create_model("ExtractionOutput", __base__=BaseOutput, **fields)
    setattr(
        model,
        "__ae_extraction_tools__",
        tuple(
            normalize_tool_spec(t) for t in (getattr(schema_config, "tools", None) or ())
        ),
    )
    setattr(
        model,
        "__ae_compute_validators__",
        tuple(
            normalize_validator_spec(v)
            for v in (getattr(schema_config, "compute_validators", None) or ())
        ),
    )
    raw_dedup_fields = getattr(schema_config, "dedup_key_fields", None)
    setattr(
        model,
        "__ae_dedup_key_fields__",
        tuple(str(f) for f in raw_dedup_fields) if raw_dedup_fields else (),
    )
    raw_unit_pairs = getattr(schema_config, "unit_pairs", None)
    setattr(
        model,
        "__ae_unit_pairs__",
        (
            tuple((str(p[0]), str(p[1])) for p in raw_unit_pairs if len(p) == 2)
            if raw_unit_pairs
            else ()
        ),
    )

    logger.info("Created output model 'ExtractionOutput'")

    return model


def _parse_json_or_literal(raw: str) -> Any:
    """Parse a JSON or Python-literal container string."""
    try:
        return json.loads(raw)
    except (ValueError, TypeError):
        return ast.literal_eval(raw)


def _convert_scalar_value(value: Any, target_type: Any, spec: FieldSpec) -> Any:
    """Convert a single value to target_type (str, int, float, bool, Any)."""
    if target_type is Any:
        return value
    if target_type is float:
        return _parse_localized_float(
            value,
            decimal_separator=spec.decimal_separator,
            thousands_sep=spec.thousands_sep,
        )
    if target_type is int:
        if isinstance(value, bool):
            raise ValueError("boolean cannot be converted to int")
        if isinstance(value, float):
            if not math.isfinite(value) or not value.is_integer():
                raise ValueError(f"cannot convert non-integer float {value!r} to int")
            return int(value)
        return int(value)
    if target_type is bool:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "1", "yes"):
                return True
            if lowered in ("false", "0", "no"):
                return False
            raise ValueError(f"cannot convert {value!r} to bool")
        return bool(value)
    return str(value)


def _convert_subrecord_value(
    value: Any,
    sub_fields: Optional[Dict[str, FieldSpec]],
    sub_model: Optional[Type[BaseModel]],
) -> Any:
    """Convert dict/JSON/BaseModel into a SubRecord BaseModel (or dict if no sub_model)."""
    if sub_model is not None and isinstance(value, sub_model):
        return value
    if isinstance(value, BaseModel):
        data = value.model_dump(mode="python")
    elif isinstance(value, dict):
        data = dict(value)
    elif isinstance(value, str):
        parsed = _parse_json_or_literal(value.strip())
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected dict/object for SubRecord, got {type(parsed).__name__}")
        data = parsed
    else:
        raise ValueError(f"Expected dict/JSON for SubRecord, got {type(value).__name__}")

    if sub_fields:
        converted_data: Dict[str, Any] = {}
        for sub_name, sub_spec in sub_fields.items():
            if sub_name in data and data[sub_name] is not None:
                converted_data[sub_name] = _convert_value_to_type(data[sub_name], sub_spec)
            elif sub_name in data:
                converted_data[sub_name] = sub_spec.default if not sub_spec.required else None
        for k, v in data.items():
            if k not in converted_data:
                converted_data[k] = v
        data = converted_data

    return sub_model(**data) if sub_model is not None else data


def _coerce_literal_value(value: Any, choices: tuple[Any, ...], spec: FieldSpec) -> Any:
    """Coerce raw input against typed Literal choices (str, int, float, bool, None).

    Note: ``google.genai.types.Schema`` requires string enums for Gemini OpenAPI schemas;
    non-string ``Literal`` choices (int/float/bool) are supported for Pydantic models and
    ``create_row_converter``.
    """
    for choice in choices:
        if isinstance(choice, bool) != isinstance(value, bool):
            continue
        if value == choice and type(value) is type(choice):
            return choice

    for choice in choices:
        if isinstance(choice, bool) != isinstance(value, bool):
            continue
        if value == choice:
            return choice

    for choice in choices:
        if choice is None:
            if value is None:
                return None
            continue
        if isinstance(choice, bool):
            if isinstance(value, (bool, str, int)):
                if isinstance(value, int) and value not in (0, 1):
                    continue
                try:
                    if _convert_scalar_value(value, bool, spec) == choice:
                        return choice
                except (ValueError, TypeError):
                    pass
        elif isinstance(choice, int):
            if isinstance(value, bool):
                continue
            try:
                if isinstance(value, str):
                    stripped = value.strip()
                    if "." in stripped or "e" in stripped.lower():
                        fval = float(stripped)
                        if fval.is_integer() and int(fval) == choice:
                            return choice
                        continue
                if _convert_scalar_value(value, int, spec) == choice:
                    return choice
            except (ValueError, TypeError):
                pass
        elif isinstance(choice, float):
            if isinstance(value, bool):
                continue
            try:
                if _convert_scalar_value(value, float, spec) == choice:
                    return choice
            except (ValueError, TypeError):
                pass
        elif isinstance(choice, str):
            if isinstance(value, str):
                if value == choice or value.strip() == choice:
                    return choice
            elif str(value) == choice:
                return choice

    raise ValueError(f"Value {value!r} does not match Literal choices {choices!r}")


def _convert_value_to_type(
    value: Any,
    spec: FieldSpec,
    *,
    sub_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Convert a value to the specified type.

    Args:
        value: Value to convert.
        spec: Field specification with target type.
        sub_model: Optional dynamically built SubRecord BaseModel class.

    Returns:
        Converted value or default on failure.
    """
    if is_missing_value_marker(value):
        return spec.default if not spec.required else None
    try:
        target = spec.type
        origin = get_origin(target)
        args = get_args(target)

        if target in (float, int, bool, str):
            return _convert_scalar_value(value, target, spec)

        if origin is Literal:
            return _coerce_literal_value(value, args, spec)

        if target == SUBRECORD_TYPE_STR:
            return _convert_subrecord_value(value, spec.sub_fields, sub_model)

        if target is list or origin is list or target == LIST_SUBRECORD_TYPE_STR:
            elem_type: Any = Any
            if target == LIST_SUBRECORD_TYPE_STR:
                elem_type = SUBRECORD_TYPE_STR
            elif origin is list and args:
                elem_type = args[0]

            if isinstance(value, (list, tuple)):
                raw_items = list(value)
            elif isinstance(value, str):
                s = value.strip()
                if s.startswith("[") and s.endswith("]"):
                    parsed = _parse_json_or_literal(s)
                    if not isinstance(parsed, list):
                        raise ValueError("Expected list JSON")
                    raw_items = parsed
                elif ";" in s:
                    raw_items = [item.strip() for item in s.split(";") if item.strip()]
                elif "," in s and elem_type is str:
                    raw_items = [item.strip() for item in s.split(",") if item.strip()]
                else:
                    raw_items = [s] if s else []
            else:
                raise ValueError(f"Cannot convert {type(value).__name__} to list")

            if elem_type == SUBRECORD_TYPE_STR:
                return [
                    _convert_subrecord_value(item, spec.sub_fields, sub_model)
                    for item in raw_items
                ]
            if elem_type is Any:
                return raw_items
            return [_convert_scalar_value(item, elem_type, spec) for item in raw_items]

        if target is dict or origin is dict or target == DICT_SUBRECORD_TYPE_STR:
            val_type: Any = Any
            if target == DICT_SUBRECORD_TYPE_STR:
                val_type = SUBRECORD_TYPE_STR
            elif origin is dict and len(args) == 2:
                val_type = args[1]

            if isinstance(value, dict):
                raw_dict = dict(value)
            elif isinstance(value, str):
                parsed = _parse_json_or_literal(value.strip())
                if not isinstance(parsed, dict):
                    raise ValueError("Expected dict JSON")
                raw_dict = parsed
            else:
                raise ValueError(f"Cannot convert {type(value).__name__} to dict")

            if val_type == SUBRECORD_TYPE_STR:
                return {
                    str(k): _convert_subrecord_value(v, spec.sub_fields, sub_model)
                    for k, v in raw_dict.items()
                }
            if val_type is Any:
                return {str(k): v for k, v in raw_dict.items()}
            return {str(k): _convert_scalar_value(v, val_type, spec) for k, v in raw_dict.items()}

        return str(value)
    except (ValueError, TypeError, SyntaxError):
        logger.debug(f"Failed to convert '{value}' to {spec.type}")
        return spec.default if not spec.required else None


def _extract_field_value(
    row: Any,
    field_name: str,
    spec: FieldSpec,
    row_converter: Any,
    *,
    sub_model: Optional[Type[BaseModel]] = None,
) -> Any:
    """Extract and convert a single field value from a row.

    Args:
        row: Pandas Series or mapping with data.
        field_name: Name of the field.
        spec: Field specification.
        row_converter: RowConverterConfig for column name mapping.

    Returns:
        Extracted and converted value.
    """
    import pandas

    # Get possible column names for this field
    column_names = row_converter.get_column_names(field_name)

    # Try each column name in order
    value = None
    for col in column_names:
        has_col = (
            (col in row.index)
            if hasattr(row, "index") and not isinstance(row, (dict, list, tuple))
            else (col in row)
        )
        if has_col:
            val = row.get(col) if hasattr(row, "get") else row[col]
            is_na = False
            if val is None:
                is_na = True
            elif not isinstance(val, (list, tuple, dict, set, BaseModel)):
                try:
                    na_res = pandas.isna(val)
                    is_na = (
                        bool(na_res)
                        if isinstance(na_res, (bool,)) or hasattr(na_res, "__bool__")
                        else False
                    )
                except Exception:
                    is_na = False
            if not is_na and is_missing_value_marker(val):
                is_na = True
            if not is_na:
                value = val
                break

    # Handle None/missing values
    if value is None:
        if spec.required:
            return None  # Will cause validation to fail
        return spec.default

    # Convert to appropriate type
    return _convert_value_to_type(value, spec, sub_model=sub_model)


def _unwrap_sub_model(annotation: Any) -> Optional[Type[BaseModel]]:
    """Extract nested BaseModel class from Optional/List/Dict annotations on a record field."""
    if annotation is None:
        return None
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return annotation
    for arg in get_args(annotation):
        found = _unwrap_sub_model(arg)
        if found is not None:
            return found
    return None


def create_row_converter(
    schema_config: SchemaConfig,
    record_model: Type[BaseModel],
):
    """Dynamically create a row-to-record converter function.

    Creates a function that converts a pandas Series to a record model
    instance based on the row_converter configuration.

    Args:
        schema_config: Schema configuration with row_converter mapping.
        record_model: Generated record model class.

    Returns:
        Function that converts pandas Series to record model.
    """
    sub_models: Dict[str, Optional[Type[BaseModel]]] = {}
    model_fields = getattr(record_model, "model_fields", {})
    for field_name, spec in schema_config.fields.items():
        if spec.sub_fields and field_name in model_fields:
            sub_models[field_name] = _unwrap_sub_model(model_fields[field_name].annotation)
        else:
            sub_models[field_name] = None

    def converter(row: pandas.Series):
        """Convert pandas Series to record model.

        Args:
            row: Pandas Series containing record data.

        Returns:
            Record model instance or None if required fields missing.
        """
        # Extract all field values
        field_values = {}

        for field_name, spec in schema_config.fields.items():
            value = _extract_field_value(
                row=row,
                field_name=field_name,
                spec=spec,
                row_converter=schema_config.row_converter,
                sub_model=sub_models.get(field_name),
            )

            # Check if required field is missing
            if value is None and spec.required:
                logger.debug(f"Missing required field '{field_name}'")
                return None

            field_values[field_name] = value

        # Create record instance
        try:
            return record_model(**field_values)
        except Exception as e:
            logger.error(f"Failed to create record: {e}")
            return None

    return converter  # type: ignore[return-value]


def create_all_models(
    schema_config: SchemaConfig,
    base_class: Optional[Type[BaseModel]] = None,
) -> tuple[Type[BaseModel], Type[BaseModel]]:
    """Create both record and output models from SchemaConfig.

    Convenience function that creates both models needed for a task.

    Args:
        schema_config: Schema configuration.
        base_class: Optional base class for record model.

    Returns:
        Tuple of (record_model, output_model).
    """
    record_model = create_record_model(
        schema_config,
        base_class=base_class or schema_config.base_class,
    )

    output_model = create_output_model(schema_config, record_model)

    return record_model, output_model


def _resolve_record_model(output_model: Type[BaseModel]) -> Type[BaseModel]:
    (
        "Return the underlying record BaseModel from a collection output model, or output_model "
        "itself."
    )
    if hasattr(output_model, "model_fields") and "records" in output_model.model_fields:
        annotation = output_model.model_fields["records"].annotation
        args = getattr(annotation, "__args__", None)
        if args and isinstance(args[0], type) and issubclass(args[0], BaseModel):
            return args[0]
    return output_model


def extract_field_validators(output_model: Type[BaseModel]) -> Dict[str, List[FieldValidatorSpec]]:
    """Extract declarative FieldValidatorSpec metadata attached to each record field."""
    if not output_model or not hasattr(output_model, "model_fields"):
        return {}

    target_model = _resolve_record_model(output_model)
    validators_by_field: Dict[str, List[FieldValidatorSpec]] = {}
    for name, field_info in target_model.model_fields.items():
        meta = getattr(field_info, "metadata", None) or ()
        specs = [item for item in meta if isinstance(item, FieldValidatorSpec)]
        if specs:
            validators_by_field[name] = specs
    return validators_by_field


def extract_schema_tools(output_model: Optional[Type[BaseModel]]) -> List[ExtractionToolSpec]:
    """Extract declarative ExtractionToolSpec entries attached to an ExtractionOutput model."""
    if not output_model:
        return []
    raw_tools = getattr(output_model, "__ae_extraction_tools__", None) or ()
    return [normalize_tool_spec(t) for t in raw_tools]


def extract_compute_validators(output_model: Optional[Type[BaseModel]]) -> List[FieldValidatorSpec]:
    """Extract schema-level compute_validators attached to an ExtractionOutput or Record model."""
    if not output_model:
        return []
    raw_specs = getattr(output_model, "__ae_compute_validators__", None)
    if not raw_specs:
        target_model = _resolve_record_model(output_model)
        raw_specs = getattr(target_model, "__ae_compute_validators__", None)
    if not raw_specs:
        return []
    return [normalize_validator_spec(v) for v in raw_specs]


def extract_schema_field_constraints(output_model: Type[BaseModel]) -> Dict[str, Dict[str, Any]]:
    """Extract normalized JSON-Schema constraints for each field of an output or record model.

    Returns:
        Mapping from field name to dict containing optional keys:
        'required', 'default', 'description', 'enum', 'pattern', 'minimum', 'maximum', 'type'.
    """
    if not output_model or not hasattr(output_model, "model_fields"):
        return {}

    target_model = _resolve_record_model(output_model)
    try:
        json_schema = target_model.model_json_schema()
    except Exception:
        json_schema = {}
    properties = json_schema.get("properties", {}) if isinstance(json_schema, dict) else {}
    defs = json_schema.get("$defs", {}) if isinstance(json_schema, dict) else {}

    def _resolve_ref(schema_node: Dict[str, Any]) -> Dict[str, Any]:
        ref = schema_node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/$defs/"):
            target_def = defs.get(ref.split("#/$defs/", 1)[1])
            if isinstance(target_def, dict):
                return target_def
        return schema_node

    from pydantic_core import PydanticUndefined

    constraints: Dict[str, Dict[str, Any]] = {}
    for name, field in target_model.model_fields.items():
        prop = _resolve_ref(properties.get(name, {}) if isinstance(properties, dict) else {})
        # Flatten anyOf (e.g. Optional[Literal[...]] or Optional[SubRecord])
        # to inspect inner constraints
        candidates = [prop]
        if isinstance(prop.get("anyOf"), list):
            candidates.extend(
                _resolve_ref(sub)
                for sub in prop["anyOf"]
                if isinstance(sub, dict) and sub.get("type") != "null"
            )

        info: Dict[str, Any] = {
            "required": field.is_required(),
        }
        if not field.is_required() and field.default is not PydanticUndefined:
            info["default"] = field.default
        if field.description and field.description.strip():
            info["description"] = field.description.strip()

        for cand in candidates:
            if "enum" in cand and "enum" not in info:
                info["enum"] = list(cand["enum"])
            if "pattern" in cand and "pattern" not in info:
                info["pattern"] = cand["pattern"]
            if "minimum" in cand and "minimum" not in info:
                info["minimum"] = cand["minimum"]
            if "maximum" in cand and "maximum" not in info:
                info["maximum"] = cand["maximum"]
            if "type" in cand and cand["type"] != "null" and "type" not in info:
                info["type"] = cand["type"]
            if "items" in cand and isinstance(cand["items"], dict) and "items" not in info:
                info["items"] = _resolve_ref(cand["items"])
            if (
                "additionalProperties" in cand
                and isinstance(cand["additionalProperties"], dict)
                and "additionalProperties" not in info
            ):
                info["additionalProperties"] = _resolve_ref(cand["additionalProperties"])

        field_meta = getattr(field, "metadata", None) or ()
        val_names = [m.name for m in field_meta if isinstance(m, FieldValidatorSpec)]
        if val_names:
            info["validators"] = val_names
        for m in field_meta:
            if isinstance(m, FieldPatternSpec) and "pattern" not in info:
                info["pattern"] = m.pattern

        constraints[name] = info

    return constraints

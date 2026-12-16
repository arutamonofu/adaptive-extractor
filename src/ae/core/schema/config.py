"""Schema configuration dataclasses for dynamic schema generation.

This module provides the core data structures for defining schemas declaratively
using SchemaConfig and FieldSpec, enabling dynamic model and signature generation.
"""

import ast
import hashlib
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Tuple, Type, Union, get_args, get_origin

from pydantic import BaseModel
from pydantic import Field as PydanticField

from .tools import (
    ExtractionToolSpec,
    normalize_tool_spec,
    validate_tool_config,
)
from .validators import (
    FieldValidatorSpec,
    has_field_validator,
    normalize_validator_spec,
    validate_validator_config,
)


@dataclass(frozen=True)
class FieldPatternSpec:
    """Metadata-only regex pattern (excluded from JSON Schema to prevent CRANE decoder issues)."""

    pattern: str


SUBRECORD_TYPE_STR = "SubRecord"
LIST_SUBRECORD_TYPE_STR = "list[SubRecord]"
DICT_SUBRECORD_TYPE_STR = "dict[str, SubRecord]"
_SUBRECORD_TYPES = frozenset({SUBRECORD_TYPE_STR, LIST_SUBRECORD_TYPE_STR, DICT_SUBRECORD_TYPE_STR})

_SCALAR_TYPE_NAMES: Dict[str, Type[Any]] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": float,
    "bool": bool,
    "boolean": bool,
}

_LIST_ELEM_TYPES: Dict[str, Any] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": float,
    "bool": bool,
    "boolean": bool,
    "subrecord": SUBRECORD_TYPE_STR,
}

_DICT_VALUE_TYPES: Dict[str, Any] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": float,
    "bool": bool,
    "boolean": bool,
    "any": Any,
    "subrecord": SUBRECORD_TYPE_STR,
}


def normalize_field_type(type_spec: Any) -> Any:
    """Normalize a schema field type specification without silent fallback."""
    if type_spec in (str, int, float, bool, list, dict):
        return type_spec

    origin = get_origin(type_spec)
    args = get_args(type_spec)
    if origin is list:
        if not args:
            return list
        if len(args) == 1 and args[0] in (str, int, float, bool):
            return list[args[0]]  # type: ignore[valid-type]
        raise ValueError(f"Unsupported list element type in {type_spec!r}")
    if origin is dict:
        if not args:
            return dict
        if len(args) == 2 and args[0] is str and args[1] in (str, int, float, bool, Any):
            return dict[str, args[1]]  # type: ignore[valid-type]
        raise ValueError(f"Unsupported dict type arguments in {type_spec!r}")
    if origin is Literal:
        if not args:
            raise ValueError("Literal type must specify at least one choice")
        return type_spec

    if isinstance(type_spec, str):
        raw = type_spec.strip()
        if not raw:
            raise ValueError("Field type specification cannot be empty")
        lower = raw.lower()
        if lower in _SCALAR_TYPE_NAMES:
            return _SCALAR_TYPE_NAMES[lower]
        if lower == "list":
            return list
        if lower == "dict":
            return dict
        if lower == "subrecord":
            return SUBRECORD_TYPE_STR

        if lower.startswith("list[") and raw.endswith("]"):
            inner = raw[5:-1].strip()
            inner_lower = inner.lower()
            if inner_lower not in _LIST_ELEM_TYPES:
                raise ValueError(f"Unsupported list element type {inner!r} in {type_spec!r}")
            elem = _LIST_ELEM_TYPES[inner_lower]
            if elem == SUBRECORD_TYPE_STR:
                return LIST_SUBRECORD_TYPE_STR
            return list[elem]  # type: ignore[valid-type]

        if lower.startswith("dict[") and raw.endswith("]"):
            inner = raw[5:-1].strip()
            if "," not in inner:
                raise ValueError(f"dict[...] requires key and value types in {type_spec!r}")
            key_raw, val_raw = [part.strip() for part in inner.split(",", 1)]
            if key_raw.lower() not in ("str", "string"):
                raise ValueError(f"dict[...] key type must be str, got {key_raw!r}")
            val_lower = val_raw.lower()
            if val_lower not in _DICT_VALUE_TYPES:
                raise ValueError(f"Unsupported dict value type {val_raw!r} in {type_spec!r}")
            val_t = _DICT_VALUE_TYPES[val_lower]
            if val_t == SUBRECORD_TYPE_STR:
                return DICT_SUBRECORD_TYPE_STR
            return dict[str, val_t]  # type: ignore[valid-type]

        if raw.startswith("Literal[") and raw.endswith("]"):
            inner = raw[8:-1].strip()
            if not inner:
                raise ValueError(f"Empty Literal choices in {type_spec!r}")
            try:
                parsed = ast.literal_eval(f"[{inner}]")
            except (ValueError, SyntaxError) as exc:
                raise ValueError(f"Invalid Literal choices in {type_spec!r}: {exc}") from exc
            if not isinstance(parsed, list) or not parsed:
                raise ValueError(f"Empty Literal choices in {type_spec!r}")
            choices: List[Any] = []
            for item in parsed:
                if not isinstance(item, (str, int, float, bool)) and item is not None:
                    raise ValueError(
                        f"Unsupported Literal choice {item!r} in {type_spec!r}"
                    )
                choices.append(item)
            return Literal[tuple(choices)]  # type: ignore[valid-type]

    raise ValueError(f"Unsupported field type specification: {type_spec!r}")


def format_field_type(type_spec: Any) -> str:
    """Format a normalized field type specification into a canonical string."""
    if type_spec in (str, int, float, bool, list, dict):
        return type_spec.__name__
    if type_spec is Any:
        return "Any"
    if isinstance(type_spec, str):
        return type_spec

    origin = get_origin(type_spec)
    args = get_args(type_spec)
    if origin is list:
        if not args:
            return "list"
        return f"list[{format_field_type(args[0])}]"
    if origin is dict:
        if not args:
            return "dict"
        return f"dict[{format_field_type(args[0])}, {format_field_type(args[1])}]"
    if origin is Literal:
        return f"Literal[{', '.join(repr(a) for a in args)}]"

    return getattr(type_spec, "__name__", str(type_spec))


@dataclass
class VisualDomainProfileConfig:
    """Declarative domain-isolation profile for ingestion visual processing (ADR-003)."""

    name: str = "generic"
    enable_ocsr: bool = False
    enable_rdkit: bool = False
    enable_markush: bool = False
    enable_chemistry_callouts: bool = False
    keep_microscopy: bool = False
    default_visual_type: str = "mixed"
    allow_coordination_complexes: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("VisualDomainProfileConfig.name must be a non-empty string")
        self.name = self.name.strip()
        if not isinstance(self.default_visual_type, str) or not self.default_visual_type.strip():
            raise ValueError(
                "VisualDomainProfileConfig.default_visual_type must be a non-empty string"
            )
        self.default_visual_type = self.default_visual_type.strip()
        for flag_name in (
            "enable_ocsr",
            "enable_rdkit",
            "enable_markush",
            "enable_chemistry_callouts",
            "keep_microscopy",
            "allow_coordination_complexes",
        ):
            val = getattr(self, flag_name)
            if not isinstance(val, bool):
                raise ValueError(
                    f"VisualDomainProfileConfig.{flag_name} must be a bool, "
                    f"got {type(val).__name__}"
                )
        if self.default_visual_type.lower() == "microscopy" and not self.keep_microscopy:
            raise ValueError(
                "VisualDomainProfileConfig.default_visual_type='microscopy' "
                "conflicts with keep_microscopy=False"
            )


VISUAL_DOMAIN_PRESETS: Dict[str, VisualDomainProfileConfig] = {
    "generic": VisualDomainProfileConfig(
        name="generic",
        enable_ocsr=False,
        enable_rdkit=False,
        enable_markush=False,
        enable_chemistry_callouts=False,
        keep_microscopy=False,
        default_visual_type="mixed",
        allow_coordination_complexes=False,
    ),
    "organic_molecules": VisualDomainProfileConfig(
        name="organic_molecules",
        enable_ocsr=True,
        enable_rdkit=True,
        enable_markush=True,
        enable_chemistry_callouts=True,
        keep_microscopy=False,
        default_visual_type="molecule",
        allow_coordination_complexes=False,
    ),
    "coordination_complexes": VisualDomainProfileConfig(
        name="coordination_complexes",
        enable_ocsr=True,
        enable_rdkit=True,
        enable_markush=True,
        enable_chemistry_callouts=True,
        keep_microscopy=False,
        default_visual_type="molecule",
        allow_coordination_complexes=True,
    ),
    "nanomaterials": VisualDomainProfileConfig(
        name="nanomaterials",
        enable_ocsr=False,
        enable_rdkit=False,
        enable_markush=False,
        enable_chemistry_callouts=False,
        keep_microscopy=True,
        default_visual_type="mixed",
        allow_coordination_complexes=False,
    ),
    "multicomponent": VisualDomainProfileConfig(
        name="multicomponent",
        enable_ocsr=True,
        enable_rdkit=True,
        enable_markush=True,
        enable_chemistry_callouts=True,
        keep_microscopy=True,
        default_visual_type="mixed",
        allow_coordination_complexes=True,
    ),
}


def resolve_visual_domain_profile(
    profile: Optional[Union[str, VisualDomainProfileConfig, Dict[str, Any]]],
) -> Optional[VisualDomainProfileConfig]:
    """Resolve a visual domain profile preset name, dict, or config object."""
    if profile is None:
        return None
    if isinstance(profile, VisualDomainProfileConfig):
        return replace(profile)
    if isinstance(profile, str):
        key = profile.strip().lower()
        if key not in VISUAL_DOMAIN_PRESETS:
            raise ValueError(
                f"Unknown visual_domain_profile {profile!r}. "
                f"Supported presets: {sorted(VISUAL_DOMAIN_PRESETS)}"
            )
        return replace(VISUAL_DOMAIN_PRESETS[key])
    if isinstance(profile, dict):
        valid_keys = {
            "name",
            "enable_ocsr",
            "enable_rdkit",
            "enable_markush",
            "enable_chemistry_callouts",
            "keep_microscopy",
            "default_visual_type",
            "allow_coordination_complexes",
        }
        unknown = set(profile.keys()) - valid_keys
        if unknown:
            raise ValueError(f"Unknown visual_domain_profile keys: {sorted(unknown)}")
        base_name = str(profile.get("name") or "generic").strip().lower()
        base = (
            replace(VISUAL_DOMAIN_PRESETS[base_name])
            if base_name in VISUAL_DOMAIN_PRESETS
            else VisualDomainProfileConfig(name=base_name)
        )
        return replace(base, **profile)
    raise ValueError(f"Invalid visual_domain_profile: {profile!r}")


@dataclass
class FieldSpec:
    """Specification for a single experiment field.

    Defines the type, description, and validation rules for a field
    that will be extracted by the task.

    Attributes:
        type: Python type for the field (str, float, int, Literal, etc.)
        description: Human-readable description of the field
        required: Whether the field is required (default True)
        default: Default value for optional fields (default None)
        choices: List of valid choices for Literal fields
        min_value: Minimum value for numeric fields
        max_value: Maximum value for numeric fields
        pattern: Regex pattern for string fields
        format: Optional semantic/syntactic format validator name (e.g., "smiles")
        validators: Optional list of declarative field validators
    """

    type: Union[Type[str], Type[int], Type[float], Type]
    description: str = ""
    required: bool = True
    default: Any = None
    choices: Optional[List[str]] = None
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    pattern: Optional[str] = None
    field_name: Optional[str] = None
    format: Optional[str] = None
    validators: List[Union[str, Dict[str, Any], FieldValidatorSpec]] = field(default_factory=list)
    decimal_separator: Optional[str] = None
    thousands_sep: Optional[bool] = None
    sub_fields: Optional[Dict[str, "FieldSpec"]] = None

    def __post_init__(self):
        """Validate field specification after initialization."""
        self.type = normalize_field_type(self.type)

        if self.choices and self.type is not str:
            raise ValueError("choices can only be used with str type")

        if self.pattern and self.type is not str:
            raise ValueError("pattern can only be used with str type")

        if self.min_value is not None and self.type not in (int, float):
            raise ValueError("min_value can only be used with numeric types")

        if self.max_value is not None and self.type not in (int, float):
            raise ValueError("max_value can only be used with numeric types")

        if self.decimal_separator not in (None, ".", ","):
            raise ValueError("decimal_separator must be None, '.', or ','")

        if self.thousands_sep not in (None, True, False):
            raise ValueError("thousands_sep must be None, True, or False")

        if self.decimal_separator == "," and self.thousands_sep is True:
            raise ValueError("decimal_separator=',' cannot be combined with thousands_sep=True")

        if self.decimal_separator is not None or self.thousands_sep is not None:
            if self.type not in (float, str, list[float]):
                raise ValueError(
                    "decimal_separator and thousands_sep can only be used with "
                    "float, str, or list[float] types"
                )

        is_subrecord = self.type in _SUBRECORD_TYPES
        if is_subrecord:
            if not isinstance(self.sub_fields, dict) or not self.sub_fields:
                raise ValueError(
                    f"Type {format_field_type(self.type)!r} requires a non-empty sub_fields mapping"
                )
        elif self.sub_fields is not None:
            raise ValueError(
                "sub_fields can only be used with SubRecord, list[SubRecord], "
                "or dict[str, SubRecord]"
            )

        if self.sub_fields is not None:
            for sub_name, sub_spec in self.sub_fields.items():
                if not isinstance(sub_name, str) or not sub_name.strip():
                    raise ValueError("sub_fields keys must be non-empty strings")
                if not isinstance(sub_spec, FieldSpec):
                    raise ValueError(f"sub_fields[{sub_name!r}] must be a FieldSpec instance")
                if sub_spec.field_name is None:
                    sub_spec.field_name = sub_name

        if self.format is not None:
            if not isinstance(self.format, str) or not self.format.strip():
                raise ValueError("format must be a non-empty string")
            self.format = self.format.strip()

        if self.validators is None:
            self.validators = []
        elif not isinstance(self.validators, list):
            raise ValueError("validators must be a list")
        else:
            self.validators = [normalize_validator_spec(v) for v in self.validators]

        if not self.required and self.default is None and self.choices is None:
            # Optional fields without default should have None as default
            self.default = None

    def get_effective_validators(self) -> List[FieldValidatorSpec]:
        """Return normalized list of validators implied by ``format`` and ``validators``."""
        specs: List[FieldValidatorSpec] = [normalize_validator_spec(v) for v in self.validators]
        if self.format:
            existing_names = {s.name for s in specs}
            if self.format not in existing_names:
                specs.insert(0, FieldValidatorSpec(name=self.format))

        eff_thousands = (
            False
            if (self.thousands_sep is False or self.decimal_separator == ",")
            else self.thousands_sep
        )
        if self.decimal_separator is not None or eff_thousands is not None:
            updated_specs: List[FieldValidatorSpec] = []
            for spec in specs:
                if spec.name == "numeric_quantity":
                    new_params = dict(spec.params)
                    if (
                        self.decimal_separator is not None
                        and "decimal_separator" not in new_params
                    ):
                        new_params["decimal_separator"] = self.decimal_separator
                    if eff_thousands is not None and "thousands_sep" not in new_params:
                        new_params["thousands_sep"] = eff_thousands
                    updated_specs.append(replace(spec, params=new_params))
                else:
                    updated_specs.append(spec)
            specs = updated_specs
        return specs

    def to_pydantic_field(self) -> "PydanticField":  # type: ignore[valid-type]
        """Convert FieldSpec to Pydantic Field.

        Returns:
            Pydantic Field with appropriate constraints.
        """
        desc = (self.description or "").strip()
        field_kwargs: Dict[str, Any] = {}
        if desc:
            field_kwargs["description"] = desc

        if not self.required:
            field_kwargs["default"] = self.default

        if self.min_value is not None:
            field_kwargs["ge"] = self.min_value

        if self.max_value is not None:
            field_kwargs["le"] = self.max_value

        return PydanticField(**field_kwargs)


@dataclass
class RowConverterConfig:
    """Configuration for row-to-experiment conversion.

    Maps CSV column names to field names with fallback alternatives.

    Attributes:
        mapping: Dictionary mapping field names to list of possible CSV column names
    """

    mapping: Dict[str, List[str]] = field(default_factory=dict)

    def get_column_names(self, field_name: str) -> List[str]:
        """Get possible column names for a field.

        Args:
            field_name: Name of the field.

        Returns:
            List of possible CSV column names in priority order.
        """
        if field_name in self.mapping:
            return self.mapping[field_name]
        if field_name != field_name.lower():
            return [field_name, field_name.lower()]
        return [field_name]


@dataclass
class SchemaConfig:
    """Complete configuration for an extraction schema.

    This is the single source of truth for schema definition. All models,
    signatures, and converters are generated from this configuration.

    Attributes:
        name: Unique schema identifier (e.g., "nanozymes", "catalysts")
        fields: Dictionary of field specifications
        compare_fields: List of field names to compare during evaluation
        float_tolerance: Tolerance for float comparisons (0.0 to 1.0)
        instruction_file: Path to instruction file for DSPy signature (relative to project root)
        row_converter: Configuration for CSV row conversion
        base_class: Base class for record model (e.g., Record)
    """

    name: str
    fields: Dict[str, FieldSpec] = field(default_factory=dict)
    compare_fields: List[str] = field(default_factory=list)
    float_tolerance: float = 0.05
    instruction_file: Optional[str] = None
    row_converter: RowConverterConfig = field(default_factory=RowConverterConfig)
    base_class: Optional[Type[BaseModel]] = None
    judge_field_descriptions: Optional[Dict[str, str]] = None
    tools: List[Union[str, Dict[str, Any], ExtractionToolSpec]] = field(default_factory=list)
    compute_validators: List[Union[str, Dict[str, Any], FieldValidatorSpec]] = field(
        default_factory=list
    )
    visual_domain_profile: Optional[Union[str, VisualDomainProfileConfig]] = None
    dedup_key_fields: Optional[List[str]] = None
    unit_pairs: Optional[List[Tuple[str, str]]] = None

    def __init__(
        self,
        name: str,
        fields: Optional[Dict[str, FieldSpec]] = None,
        compare_fields: Optional[List[str]] = None,
        float_tolerance: float = 0.05,
        instruction_file: Optional[str] = None,
        row_converter: Optional[RowConverterConfig] = None,
        base_class: Optional[Type[BaseModel]] = None,
        judge_field_descriptions: Optional[Dict[str, str]] = None,
        experiment_fields: Optional[Dict[str, FieldSpec]] = None,
        tools: Optional[List[Union[str, Dict[str, Any], ExtractionToolSpec]]] = None,
        compute_validators: Optional[List[Union[str, Dict[str, Any], FieldValidatorSpec]]] = None,
        visual_domain_profile: Optional[
            Union[str, VisualDomainProfileConfig, Dict[str, Any]]
        ] = None,
        dedup_key_fields: Optional[List[str]] = None,
        unit_pairs: Optional[List[Union[Tuple[str, str], List[str]]]] = None,
    ):
        self.name = name
        self.fields = fields if fields is not None else (experiment_fields or {})
        self.compare_fields = compare_fields or []
        self.float_tolerance = float_tolerance
        self.instruction_file = instruction_file
        self.row_converter = row_converter or RowConverterConfig()
        self.base_class = base_class
        self.judge_field_descriptions = judge_field_descriptions
        self.tools = list(tools) if tools is not None else []
        self.compute_validators = (
            [normalize_validator_spec(v) for v in compute_validators]
            if compute_validators is not None
            else []
        )
        if isinstance(visual_domain_profile, dict):
            self.visual_domain_profile = resolve_visual_domain_profile(visual_domain_profile)
        elif isinstance(visual_domain_profile, str):
            self.visual_domain_profile = visual_domain_profile.strip().lower()
        else:
            self.visual_domain_profile = visual_domain_profile
        self.dedup_key_fields = list(dedup_key_fields) if dedup_key_fields is not None else None
        self.unit_pairs = (
            [tuple(pair) for pair in unit_pairs]  # type: ignore[misc]
            if unit_pairs is not None
            else None
        )
        self.__post_init__()

    @property
    def experiment_fields(self) -> Dict[str, FieldSpec]:
        """Backward-compatible alias for fields."""
        return self.fields

    def get_visual_domain_profile(self) -> Optional[VisualDomainProfileConfig]:
        """Return resolved VisualDomainProfileConfig if configured."""
        return resolve_visual_domain_profile(self.visual_domain_profile)

    def __post_init__(self):
        """Validate schema configuration after initialization."""
        for name, spec in self.fields.items():
            if hasattr(spec, "field_name") and spec.field_name is None:
                spec.field_name = name

        if not self.name or not isinstance(self.name, str):
            raise ValueError("Schema name must be a non-empty string")

        if not self.fields:
            raise ValueError("Schema must have at least one field")

        if not self.compare_fields:
            raise ValueError("Schema must have at least one compare field")

        if not isinstance(self.compare_fields, list):
            raise ValueError("compare_fields must be a list")

        if not 0 <= self.float_tolerance <= 1:
            raise ValueError("float_tolerance must be between 0 and 1")

        # Validate compare_fields exist in fields
        field_names = set(self.fields.keys())
        invalid_fields = [f for f in self.compare_fields if f not in field_names]
        if invalid_fields:
            raise ValueError(
                f"compare_fields {invalid_fields} not found in fields. "
                f"Available fields: {sorted(field_names)}"
            )

        if self.visual_domain_profile is not None:
            resolve_visual_domain_profile(self.visual_domain_profile)

        if self.dedup_key_fields is not None:
            if not isinstance(self.dedup_key_fields, list) or not self.dedup_key_fields:
                raise ValueError("dedup_key_fields must be a non-empty list of field names")
            unknown_dedup = [f for f in self.dedup_key_fields if f not in field_names]
            if unknown_dedup:
                raise ValueError(f"dedup_key_fields {unknown_dedup} not found in fields")

        if self.unit_pairs is not None:
            if not isinstance(self.unit_pairs, list):
                raise ValueError("unit_pairs must be a list of (value_field, unit_field) pairs")
            normalized_pairs: List[Tuple[str, str]] = []
            for pair in self.unit_pairs:
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(
                        f"unit_pairs entry {pair!r} must be a 2-tuple (value_field, unit_field)"
                    )
                val_f, unit_f = pair[0], pair[1]
                if val_f not in field_names or unit_f not in field_names:
                    raise ValueError(f"unit_pairs entry {pair!r} references unknown field(s)")
                if val_f == unit_f:
                    raise ValueError(f"unit_pairs entry {pair!r} cannot pair a field with itself")
                normalized_pairs.append((val_f, unit_f))
            self.unit_pairs = list(dict.fromkeys(normalized_pairs))

        if self.tools is None:
            self.tools = []
        elif not isinstance(self.tools, list):
            raise ValueError("tools must be a list")
        else:
            self.tools = [normalize_tool_spec(t) for t in self.tools]

    def get_instruction(self) -> str:
        """Get the instruction text from instruction file.

        Returns:
            Instruction text.

        Raises:
            ValueError: If no instruction file is specified.
            FileNotFoundError: If instruction file not found.
        """
        if not self.instruction_file:
            raise ValueError(
                f"No instruction file specified for schema '{self.name}'."
            )

        from pathlib import Path

        instruction_path = Path(self.instruction_file)
        if not instruction_path.exists():
            raise FileNotFoundError(
                f"Instruction file not found: {self.instruction_file}. "
                "Ensure path is relative to project root"
            )
        return instruction_path.read_text(encoding="utf-8")

    def get_instruction_hash(self) -> str:
        """Get SHA256 hash of the instruction.

        Returns:
            First 12 characters of SHA256 hash.
        """
        instruction = self.get_instruction()
        return hashlib.sha256(instruction.encode()).hexdigest()[:12]

    def get_schema_hash(self) -> str:
        """Compute a structural compatibility hash of the schema fields and types.

        Only structural properties (field names, types, and required flags) affect
        agent compatibility; runtime constraints and validators (``format``,
        ``validators``, ``choices``, ``default``, ``min_value``, ``max_value``,
        ``pattern``) are excluded so refined schemas and validator updates do not
        invalidate previously saved agents.

        Returns:
            SHA256 hash string (first 12 characters).
        """
        import json

        def _canonical_sub_field(sub_spec: FieldSpec) -> Dict[str, Any]:
            sub_type_repr = (
                sub_spec.type.__name__
                if sub_spec.type in (str, int, float, bool, list, dict)
                and sub_spec.sub_fields is None
                else format_field_type(sub_spec.type)
            )
            sub_entry: Dict[str, Any] = {
                "type": sub_type_repr,
                "required": sub_spec.required,
            }
            if sub_spec.sub_fields:
                sub_entry["sub_fields"] = {
                    sub_name: _canonical_sub_field(nested_spec)
                    for sub_name, nested_spec in sorted(sub_spec.sub_fields.items())
                }
            return sub_entry

        canonical_fields = {}
        for name, spec in sorted(self.fields.items()):
            if spec.type in (str, int, float, bool, list, dict) and spec.sub_fields is None:
                type_repr = spec.type.__name__
            else:
                type_repr = format_field_type(spec.type)
            entry: Dict[str, Any] = {
                "type": type_repr,
                "required": spec.required,
                "default": None,
                "choices": None,
                "min_value": None,
                "max_value": None,
                "pattern": None,
            }
            if spec.sub_fields:
                entry["sub_fields"] = {
                    sub_name: _canonical_sub_field(sub_spec)
                    for sub_name, sub_spec in sorted(spec.sub_fields.items())
                }
            canonical_fields[name] = entry

        canonical_json = json.dumps(canonical_fields, sort_keys=True)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:12]

    def get_validation_hash(self) -> str:
        """Compute a hash of runtime validation rules and field constraints.

        Captures ``default``, ``choices``, ``min_value``, ``max_value``,
        ``pattern``, ``format``, and ``validators`` separately from structural
        agent compatibility.

        Returns:
            SHA256 hash string (first 12 characters).
        """
        import json

        def _validation_entry(spec: FieldSpec) -> Dict[str, Any]:
            entry: Dict[str, Any] = {
                "default": spec.default,
                "choices": spec.choices,
                "min_value": spec.min_value,
                "max_value": spec.max_value,
                "pattern": spec.pattern,
            }
            if spec.format is not None:
                entry["format"] = spec.format
            if spec.validators:
                entry["validators"] = [
                    normalize_validator_spec(v).to_canonical_dict()
                    for v in spec.validators
                ]
            if spec.decimal_separator is not None:
                entry["decimal_separator"] = spec.decimal_separator
            if spec.thousands_sep is not None:
                entry["thousands_sep"] = spec.thousands_sep
            if spec.sub_fields:
                entry["sub_fields"] = {
                    sub_name: _validation_entry(sub_spec)
                    for sub_name, sub_spec in sorted(spec.sub_fields.items())
                }
            return entry

        canonical_constraints: Dict[str, Any] = {}
        for name, spec in sorted(self.fields.items()):
            canonical_constraints[name] = _validation_entry(spec)

        if self.tools:
            canonical_constraints["__tools__"] = [
                normalize_tool_spec(t).to_canonical_dict() for t in self.tools
            ]
        if self.compute_validators:
            canonical_constraints["__compute_validators__"] = [
                normalize_validator_spec(v).to_canonical_dict()
                for v in self.compute_validators
            ]
        if self.dedup_key_fields is not None:
            canonical_constraints["__dedup_key_fields__"] = list(self.dedup_key_fields)
        if self.unit_pairs is not None:
            canonical_constraints["__unit_pairs__"] = [list(pair) for pair in self.unit_pairs]

        canonical_json = json.dumps(canonical_constraints, sort_keys=True)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:12]

    def get_required_fields(self) -> List[str]:
        """Get list of required field names.

        Returns:
            List of field names that are required.
        """
        return [
            name for name, spec in self.fields.items()
            if spec.required
        ]

    def get_optional_fields(self) -> List[str]:
        """Get list of optional field names.

        Returns:
            List of field names that are optional.
        """
        return [
            name for name, spec in self.fields.items()
            if not spec.required
        ]

    @property
    def field_descriptions(self) -> Dict[str, str]:
        """Get field descriptions for semantic judge.

        Returns:
            Dictionary mapping field names to their descriptions.
            Only includes fields that have a description.
        """
        if self.judge_field_descriptions is not None:
            return self.judge_field_descriptions
        return {
            name: spec.description
            for name, spec in self.fields.items()
            if spec.description
        }

    @property
    def field_constraints(self) -> Dict[str, Dict[str, Any]]:
        """Get explicit field constraints (choices, pattern, numeric bounds) for evaluation."""
        constraints: Dict[str, Dict[str, Any]] = {}
        for name, spec in self.fields.items():
            c: Dict[str, Any] = {}
            if spec.choices:
                c["choices"] = list(spec.choices)
            if spec.pattern:
                c["pattern"] = spec.pattern
            if spec.min_value is not None:
                c["min_value"] = spec.min_value
            if spec.max_value is not None:
                c["max_value"] = spec.max_value
            if c:
                constraints[name] = c
        return constraints

    @property
    def field_validators(self) -> Dict[str, List[FieldValidatorSpec]]:
        """Get normalized declarative validators configured for each field."""
        validators: Dict[str, List[FieldValidatorSpec]] = {}
        for name, spec in self.fields.items():
            effective = spec.get_effective_validators()
            if effective:
                validators[name] = effective
        return validators

    def get_field_choices(self, field_name: str) -> Optional[List[str]]:
        """Get choices for a field if it's a Literal type.

        Args:
            field_name: Name of the field.

        Returns:
            List of choices or None if not a Literal field.
        """
        if field_name not in self.fields:
            return None
        return self.fields[field_name].choices

    def to_dict(self) -> Dict[str, Any]:
        """Convert SchemaConfig to dictionary.

        Returns:
            Dictionary representation of the config.
        """
        from dataclasses import asdict
        return asdict(self)

    def validate(self) -> list[str]:
        """Validate SchemaConfig completeness and consistency.

        Performs comprehensive validation of the schema configuration,
        checking all fields, compare_fields, and instruction.

        Returns:
            List of validation error messages (empty if valid).
        """
        errors: list[str] = []

        # Validate name
        if not self.name or not isinstance(self.name, str):
            errors.append("Schema name must be a non-empty string")

        # Validate fields
        if not self.fields:
            errors.append("Schema must have at least one field")
        else:
            for field_name, spec in self.fields.items():
                field_errors = self._validate_field_spec(field_name, spec)
                errors.extend(field_errors)

        # Validate compare_fields
        if not self.compare_fields:
            errors.append("Schema must have at least one compare field")
        elif not isinstance(self.compare_fields, list):
            errors.append("compare_fields must be a list")
        else:
            field_names = set(self.fields.keys())
            invalid_fields = [f for f in self.compare_fields if f not in field_names]
            if invalid_fields:
                errors.append(
                    f"compare_fields {invalid_fields} not found in fields. "
                    f"Available fields: {sorted(field_names)}"
                )

        # Validate float_tolerance
        if not isinstance(self.float_tolerance, (int, float)):
            errors.append("float_tolerance must be a number")
        elif not 0 <= self.float_tolerance <= 1:
            errors.append("float_tolerance must be between 0 and 1")

        # Validate row_converter mapping
        for field_name in self.row_converter.mapping:
            if field_name not in self.fields:
                errors.append(
                    f"row_converter references unknown field '{field_name}'"
                )

        # Re-validate profile, dedup_key_fields, and unit_pairs (guards post-init mutation)
        if self.visual_domain_profile is not None:
            try:
                resolve_visual_domain_profile(self.visual_domain_profile)
            except Exception as exc:
                errors.append(f"Invalid visual_domain_profile: {exc}")

        field_names = set(self.fields.keys())
        if self.dedup_key_fields is not None:
            if not isinstance(self.dedup_key_fields, list) or not self.dedup_key_fields:
                errors.append("dedup_key_fields must be a non-empty list of field names")
            else:
                unknown_dedup = [f for f in self.dedup_key_fields if f not in field_names]
                if unknown_dedup:
                    errors.append(f"dedup_key_fields {unknown_dedup} not found in fields")

        if self.unit_pairs is not None:
            if not isinstance(self.unit_pairs, list):
                errors.append("unit_pairs must be a list of (value_field, unit_field) pairs")
            else:
                for pair in self.unit_pairs:
                    if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                        errors.append(
                            f"unit_pairs entry {pair!r} must be a 2-tuple (value_field, unit_field)"
                        )
                        continue
                    val_f, unit_f = pair[0], pair[1]
                    if val_f not in field_names or unit_f not in field_names:
                        errors.append(f"unit_pairs entry {pair!r} references unknown field(s)")
                    elif val_f == unit_f:
                        errors.append(
                            f"unit_pairs entry {pair!r} cannot pair a field with itself"
                        )

        # Validate declarative extraction tools
        for raw_tool in self.tools:
            try:
                t_spec = normalize_tool_spec(raw_tool)
            except Exception as exc:
                errors.append(f"Invalid extraction tool spec: {exc}")
                continue
            for t_err in validate_tool_config(t_spec):
                errors.append(f"Extraction tool: {t_err}")

        # Validate record-level compute validators
        for raw_cv in self.compute_validators:
            try:
                cv_spec = normalize_validator_spec(raw_cv)
            except Exception as exc:
                errors.append(f"Invalid compute validator spec: {exc}")
                continue
            for cv_err in validate_validator_config(cv_spec):
                errors.append(f"Compute validator: {cv_err}")

        return errors

    def _validate_field_spec(
        self, field_name: str, spec: FieldSpec
    ) -> list[str]:
        """Validate a single FieldSpec.

        Args:
            field_name: Name of the field.
            spec: Field specification to validate.

        Returns:
            List of validation error messages.
        """
        errors: list[str] = []

        # Validate description
        if not spec.description:
            errors.append(f"Field '{field_name}' must have a description")

        # Validate choices
        if spec.choices:
            if spec.type is not str:
                errors.append(
                    f"Field '{field_name}': choices can only be used with str type"
                )
            elif not isinstance(spec.choices, list) or not spec.choices:
                errors.append(
                    f"Field '{field_name}': choices must be a non-empty list"
                )
            elif spec.default is not None and spec.default not in spec.choices:
                errors.append(
                    f"Field '{field_name}': default {spec.default!r} must be one of choices "
                    f"{spec.choices}"
                )

        # Validate numeric constraints
        if spec.min_value is not None and spec.type not in (int, float):
            errors.append(
                f"Field '{field_name}': min_value can only be used with numeric types"
            )

        if spec.max_value is not None and spec.type not in (int, float):
            errors.append(
                f"Field '{field_name}': max_value can only be used with numeric types"
            )

        if (
            spec.min_value is not None
            and spec.max_value is not None
            and spec.min_value > spec.max_value
        ):
            errors.append(
                f"Field '{field_name}': min_value cannot be greater than max_value"
            )

        # Validate pattern
        if spec.pattern and spec.type is not str:
            errors.append(
                f"Field '{field_name}': pattern can only be used with str type"
            )

        # Validate format
        if spec.format is not None and not has_field_validator(spec.format):
            errors.append(
                f"Field '{field_name}': unknown format validator {spec.format!r}"
            )

        # Validate declarative validators
        for raw_val in spec.validators:
            try:
                v_spec = normalize_validator_spec(raw_val)
            except Exception as exc:
                errors.append(f"Field '{field_name}': invalid validator spec: {exc}")
                continue
            for v_err in validate_validator_config(v_spec):
                errors.append(f"Field '{field_name}': {v_err}")
            if v_spec.on_error == "nullify" and spec.required and spec.default is None:
                errors.append(
                    f"Field '{field_name}': validator {v_spec.name!r} uses on_error='nullify' "
                    "but field is required with no default"
                )

        # Validate sub_fields recursively
        if spec.sub_fields:
            for sub_name, sub_spec in spec.sub_fields.items():
                errors.extend(self._validate_field_spec(f"{field_name}.{sub_name}", sub_spec))

        return errors

    def validate_or_raise(self) -> None:
        """Validate SchemaConfig and raise exception if invalid.

        Raises:
            ValueError: If validation fails.
        """
        errors = self.validate()
        if errors:
            raise ValueError(
                f"SchemaConfig validation failed for '{self.name}':\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def __repr__(self) -> str:
        """String representation of SchemaConfig."""
        field_count = len(self.fields)
        return f"<SchemaConfig: {self.name} ({field_count} fields)>"


@dataclass
class ExtractionBundle:
    (
        "Class-container representing a fully loaded schema setup with its models, signature, and "
        "converter.\n"
        "\n"
        "    Attributes:\n"
        "        config: The core SchemaConfig instance.\n"
        "        signature: Generated DSPy signature class.\n"
        "        record_model: Generated Pydantic model for individual records.\n"
        "        output_model: Generated Pydantic output model.\n"
        "        row_converter: Generated converter function (Callable).\n"
        "    "
    )

    config: SchemaConfig
    signature: Type
    record_model: Type[BaseModel]
    output_model: Type[BaseModel]
    row_converter: Any

    @property
    def experiment_model(self) -> Type[BaseModel]:
        """Backward-compatible alias for record_model."""
        return self.record_model

    def __getitem__(self, key: str) -> Any:
        if not hasattr(self, key):
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key, default)

    def keys(self):
        return ["config", "signature", "record_model", "output_model", "row_converter"]

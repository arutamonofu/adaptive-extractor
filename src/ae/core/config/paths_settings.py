"""Paths and project configuration settings."""

import logging
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import BaseModel, Field, PrivateAttr, ValidationInfo, field_validator

logger = logging.getLogger(__name__)


class ProjectConfig(BaseModel):
    """Project-level configuration settings."""
    log_level: str = Field(
        ...,
        description="Logging level (from YAML config)"
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def validate_log_level(cls, v: str) -> str:
        """Validate log level is a valid logging level."""
        valid_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if isinstance(v, str):
            v = v.upper()
            if v not in valid_levels:
                raise ValueError(
                    f"Invalid log level: {v}. Must be one of {valid_levels}"
                )
        return v


DEFAULT_DATASET = "benzimidazole_antibiotics"


class PathsConfig(BaseModel):
    """File system paths configuration."""
    pdf_dir: Path = Field(
        default=Path(f"data/datasets/{DEFAULT_DATASET}/pdf"),
        description="Directory containing PDF files to process"
    )
    ingestion_dir: Path = Field(
        default=Path(f"data/interim/{DEFAULT_DATASET}/ingestion"),
        description="Directory for ingested/parsed document outputs"
    )
    ground_truth_file: Path = Field(
        default=Path(f"data/datasets/{DEFAULT_DATASET}/ground_truth/ground_truth.csv"),
        description="Path to ground truth CSV file"
    )
    splits_file: Path = Field(
        default=Path(f"data/datasets/{DEFAULT_DATASET}/sampling/splits.json"),
        description="Path to JSON file with data splits (train/val/test)"
    )
    agents_dir: Path = Field(
        default=Path(f"data/processed/{DEFAULT_DATASET}/agents"),
        description="Directory for storing trained agents"
    )
    extracted_dir: Path = Field(
        default=Path(f"data/processed/{DEFAULT_DATASET}/extracted"),
        description="Directory for final extraction outputs"
    )
    config_dir: Path = Field(
        default=Path("config"),
        description="Directory for configuration files"
    )
    schema_file: Path = Field(
        default=Path("config/schema.yaml"),
        description="Path to extraction schema YAML file"
    )
    baseline_prompt_file: Path = Field(
        default=Path("config/baseline_instruction.txt"),
        description="Path to baseline instruction text file"
    )
    generated_prompt_file: Path = Field(
        default=Path(f"data/interim/{DEFAULT_DATASET}/semantic_optimization/generated_instruction.txt"),
        description="Path to generated/optimized instruction text file"
    )
    generated_schema_file: Path = Field(
        default=Path(f"data/interim/{DEFAULT_DATASET}/semantic_optimization/generated_schema.yaml"),
        description="Path to generated/refined extraction schema YAML file"
    )
    chart_prompt_file: Path = Field(
        default=Path("config/chart_instruction.txt"),
        description="Path to optional chart prompt instruction file"
    )
    dataset: str = Field(
        default=DEFAULT_DATASET,
        description="Dataset profile name for isolated dataset/interim/processed paths"
    )
    dataset_root: Optional[Path] = Field(
        default=None,
        description="Optional root directory for dataset inputs"
    )
    _base_optional_paths: Optional[dict[str, Path]] = PrivateAttr(default=None)

    @staticmethod
    def _validate_dataset_name(name: str) -> str:
        """Validate dataset name is a single safe path segment."""
        if not name or name in (".", "..") or "/" in name or "\\" in name or ".." in name:
            raise ValueError(
                f"Invalid dataset name {name!r}: must be a single safe segment "
                "without '/', '\\', '.', or '..'"
            )
        return name

    @field_validator("dataset", mode="before")
    @classmethod
    def validate_dataset(cls, v: Any) -> str:
        """Validate dataset profile name is a non-empty safe path segment."""
        if not isinstance(v, str):
            raise ValueError(f"Invalid dataset name {v!r}: expected str")
        cleaned = v.strip()
        return cls._validate_dataset_name(cleaned)

    @field_validator(
        "pdf_dir",
        "ingestion_dir",
        "ground_truth_file",
        "splits_file",
        "agents_dir",
        "extracted_dir",
        "config_dir",
        "schema_file",
        "baseline_prompt_file",
        "generated_prompt_file",
        "generated_schema_file",
        "chart_prompt_file",
        "dataset_root",
        mode="before",
    )
    @classmethod
    def cast_to_path(cls, v: Any, info: ValidationInfo) -> Any:
        """Cast input value to Path object."""
        if info.field_name == "dataset_root":
            if v is None or (isinstance(v, str) and not v.strip()):
                return None
        return Path(v) if v else v

    def _infer_project_root(self, base_dir: Optional[Path] = None) -> Optional[Path]:
        """Infer project root from explicit base_dir or resolved absolute paths."""
        if base_dir is not None:
            return Path(base_dir)
        if self.config_dir.is_absolute():
            return self.config_dir.parent
        if self.schema_file.is_absolute() and self.schema_file.parent.name == "config":
            return self.schema_file.parent.parent
        if self.ingestion_dir.is_absolute() and "data" in self.ingestion_dir.parts:
            parts = self.ingestion_dir.parts
            idx = len(parts) - 1 - parts[::-1].index("data")
            if idx > 0:
                return Path(*parts[:idx])
        return None

    def resolve_dataset(
        self,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
        base_dir: Optional[Path] = None,
    ) -> "PathsConfig":
        """Resolve dataset-isolated interim/processed paths and dataset inputs."""
        base_optional = self._base_optional_paths or {
            "schema_file": self.schema_file,
            "baseline_prompt_file": self.baseline_prompt_file,
            "chart_prompt_file": self.chart_prompt_file,
        }

        if dataset is not None:
            if not isinstance(dataset, str):
                raise ValueError(f"Invalid dataset name {dataset!r}: expected str")
            ds: Optional[str] = self._validate_dataset_name(dataset.strip())
        elif dataset_root is not None:
            ds = None
        else:
            ds = self.dataset

        if dataset_root is not None:
            if isinstance(dataset_root, str):
                ds_root = Path(dataset_root.strip()) if dataset_root.strip() else None
            else:
                ds_root = Path(dataset_root)
        elif dataset is not None:
            ds_root = None
        else:
            ds_root = self.dataset_root

        if ds is None and ds_root is None:
            ds = DEFAULT_DATASET

        if ds is not None:
            ds = self._validate_dataset_name(ds)

        project_root = self._infer_project_root(base_dir=base_dir)
        data_root = (project_root / "data") if project_root is not None else Path("data")

        if ds_root is not None:
            if ds_root.is_absolute() or ds_root.exists() or project_root is None:
                raw_root = ds_root
            else:
                raw_root = project_root / ds_root
            if ds is None:
                ds_name = raw_root.name or raw_root.resolve().name
                ds = self._validate_dataset_name(ds_name)
        else:
            assert ds is not None
            raw_root = data_root / "datasets" / ds

        # Convention-based raw input discovery (zero dataset-specific config files)
        if (raw_root / "pdf").is_dir():
            pdf_dir = raw_root / "pdf"
        elif (raw_root / "pdfs").is_dir():
            pdf_dir = raw_root / "pdfs"
        else:
            pdf_dir = raw_root / "pdf"

        gt_dir = raw_root / "ground_truth"
        if (gt_dir / "ground_truth.csv").is_file():
            ground_truth_file = gt_dir / "ground_truth.csv"
        elif gt_dir.is_dir():
            csv_candidates = sorted(gt_dir.glob("*.csv"))
            ground_truth_file = (
                csv_candidates[0] if csv_candidates else (gt_dir / "ground_truth.csv")
            )
        elif (raw_root / "ground_truth.csv").is_file():
            ground_truth_file = raw_root / "ground_truth.csv"
        else:
            ground_truth_file = gt_dir / "ground_truth.csv"

        sampling_dir = raw_root / "sampling"
        if (sampling_dir / "splits.json").is_file():
            splits_file = sampling_dir / "splits.json"
        elif sampling_dir.is_dir():
            json_candidates = sorted(sampling_dir.glob("*.json"))
            splits_file = json_candidates[0] if json_candidates else (sampling_dir / "splits.json")
        elif (raw_root / "splits.json").is_file():
            splits_file = raw_root / "splits.json"
        else:
            splits_file = sampling_dir / "splits.json"

        schema_file = (
            raw_root / "schema.yaml"
            if (raw_root / "schema.yaml").is_file()
            else base_optional["schema_file"]
        )
        if (raw_root / "baseline_instruction.txt").is_file():
            baseline_prompt_file = raw_root / "baseline_instruction.txt"
        elif (raw_root / "prompts" / "baseline_instruction.txt").is_file():
            baseline_prompt_file = raw_root / "prompts" / "baseline_instruction.txt"
        else:
            baseline_prompt_file = base_optional["baseline_prompt_file"]

        if (raw_root / "chart_instruction.txt").is_file():
            chart_prompt_file = raw_root / "chart_instruction.txt"
        elif (raw_root / "prompts" / "chart_instruction.txt").is_file():
            chart_prompt_file = raw_root / "prompts" / "chart_instruction.txt"
        else:
            chart_prompt_file = base_optional["chart_prompt_file"]

        interim_ds = data_root / "interim" / ds
        processed_ds = data_root / "processed" / ds

        sem_dir = interim_ds / "semantic_optimization"
        resolved = self.model_copy(
            update={
                "dataset": ds,
                "dataset_root": ds_root,
                "pdf_dir": pdf_dir,
                "ground_truth_file": ground_truth_file,
                "splits_file": splits_file,
                "schema_file": schema_file,
                "baseline_prompt_file": baseline_prompt_file,
                "chart_prompt_file": chart_prompt_file,
                "ingestion_dir": interim_ds / "ingestion",
                "generated_prompt_file": sem_dir / "generated_instruction.txt",
                "generated_schema_file": sem_dir / "generated_schema.yaml",
                "agents_dir": processed_ds / "agents",
                "extracted_dir": processed_ds / "extracted",
            }
        )
        resolved._base_optional_paths = dict(base_optional)
        return resolved

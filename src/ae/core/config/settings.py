"""Configuration settings for Adaptive Extractor.

This is a facade settings module that aggregates configuration sections from:
- paths_settings.py (ProjectConfig, PathsConfig)
- llm_settings.py (LLMConfig, LLMInstanceConfig, etc.)
- optimization_settings.py (IngestionConfig, OptimizationConfig, etc.)

Loading settings is delegated to loader.py.
"""

import logging
from pathlib import Path
from typing import Any, Optional, Union

from pydantic import Field, PrivateAttr, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ae.core.config.llm_settings import (
    KNOWN_OPENROUTER_PROVIDERS,
    ApiConfig,
    ConfigurableModelSpec,
    LLMConfig,
    LLMInstanceConfig,
    OllamaConfig,
    OllamaStudentConfig,
    OllamaTeacherConfig,
    OpenRouterServiceProviderPreferences,
    StageApiClientConfig,
)
from ae.core.config.loader import load_settings
from ae.core.config.optimization_settings import (
    CacheConfig,
    CircuitBreakerConfig,
    ExtractionConfig,
    GeminiParserConfig,
    IngestionConfig,
    SemanticOptimizationConfig,
    SyntacticOptimizationConfig,
)
from ae.core.config.paths_settings import PathsConfig, ProjectConfig

logger = logging.getLogger(__name__)

__all__ = [
    "Settings",
    "ProjectConfig",
    "PathsConfig",
    "OllamaConfig",
    "OllamaStudentConfig",
    "OllamaTeacherConfig",
    "OpenRouterServiceProviderPreferences",
    "ApiConfig",
    "LLMInstanceConfig",
    "LLMConfig",
    "KNOWN_OPENROUTER_PROVIDERS",
    "GeminiParserConfig",
    "IngestionConfig",
    "SyntacticOptimizationConfig",
    "ExtractionConfig",
    "CacheConfig",
    "CircuitBreakerConfig",
    "SemanticOptimizationConfig",
]


class Settings(BaseSettings):
    """Main application settings with environment variable support."""
    version: int = Field(
        ...,
        description="Configuration schema version"
    )
    project: ProjectConfig
    paths: PathsConfig
    llm: Optional[LLMConfig] = None
    semantic_judge: Optional[Union[ConfigurableModelSpec, LLMInstanceConfig]] = None
    ingestion: IngestionConfig
    syntactic_optimization: SyntacticOptimizationConfig
    extraction: ExtractionConfig
    cache: CacheConfig
    circuit_breaker: CircuitBreakerConfig
    semantic_optimization: SemanticOptimizationConfig = Field(
        default_factory=SemanticOptimizationConfig
    )
    config_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Configuration directory path used to load these settings",
    )
    _base_paths: Optional[PathsConfig] = PrivateAttr(default=None)
    _profile_from_schema: bool = PrivateAttr(default=False)

    def _sync_visual_domain_profile_from_schema(self) -> None:
        """Propagate visual_domain_profile from paths.schema_file to ingestion."""
        if self.ingestion is None or self.paths is None:
            return
        if (
            self.ingestion.visual_domain_profile is not None
            and not self._profile_from_schema
        ):
            return

        schema_file = self.paths.schema_file
        raw_profile: Any = None
        if schema_file is not None and Path(schema_file).is_file():
            try:
                import yaml

                loaded = yaml.safe_load(
                    Path(schema_file).read_text(encoding="utf-8")
                )
                if isinstance(loaded, dict):
                    raw_profile = loaded.get("visual_domain_profile")
            except Exception as exc:
                logger.warning(
                    "Could not read visual_domain_profile from %s: %s",
                    schema_file,
                    exc,
                )

        if raw_profile is not None:
            from ae.core.schema.config import resolve_visual_domain_profile

            self.ingestion.visual_domain_profile = resolve_visual_domain_profile(
                raw_profile
            )
            self._profile_from_schema = True
        elif self._profile_from_schema:
            self.ingestion.visual_domain_profile = None
            self._profile_from_schema = False

    def _resolve_relative_paths(self) -> None:
        """Resolve any remaining relative PathsConfig fields when a project root is known."""
        if self.paths is None:
            return
        project_root = self.paths._infer_project_root()
        if project_root is None and self.config_path is not None:
            if self.config_path.name == "config" or (self.config_path.parent / "data").is_dir():
                project_root = self.config_path.parent
        if project_root is None:
            return
        path_fields = (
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
        )
        updates: dict[str, Path] = {}
        for fname in path_fields:
            val = getattr(self.paths, fname, None)
            if isinstance(val, Path) and not val.is_absolute():
                updates[fname] = project_root / val
        if updates:
            self.paths = self.paths.model_copy(update=updates)

    @model_validator(mode="after")
    def sync_settings(self) -> "Settings":
        """Sync cross-config settings and legacy fallbacks."""
        if self.semantic_optimization is None:
            self.semantic_optimization = SemanticOptimizationConfig()

        self._resolve_relative_paths()

        path_overrides = {
            "pdf_dir",
            "ingestion_dir",
            "ground_truth_file",
            "splits_file",
            "agents_dir",
            "extracted_dir",
            "generated_prompt_file",
            "generated_schema_file",
        }
        has_explicit_dataset = bool(
            self.paths
            and (
                "dataset" in self.paths.model_fields_set
                or "dataset_root" in self.paths.model_fields_set
            )
        )
        has_explicit_paths = bool(
            self.paths and (path_overrides & self.paths.model_fields_set)
        )
        if self.paths and (
            self.paths.dataset_root is not None
            or has_explicit_dataset
            or not has_explicit_paths
        ):
            self.apply_dataset()
        else:
            if (
                self.ingestion
                and self.paths
                and getattr(self.ingestion, "ingestion_dir", None) is None
            ):
                self.ingestion.ingestion_dir = self.paths.ingestion_dir
            self._sync_visual_domain_profile_from_schema()

        # Sync llm between root and syntactic_optimization.llm for backward compatibility
        if (
            self.syntactic_optimization
            and getattr(self.syntactic_optimization, "llm", None) is not None
        ):
            if self.llm is None:
                self.llm = self.syntactic_optimization.llm
        elif self.llm is not None and self.syntactic_optimization:
            self.syntactic_optimization.llm = self.llm

        # Sync independent top-level semantic_judge into llm.semantic_judge when available
        if self.semantic_judge is not None and self.llm is not None:
            try:
                resolved_judge = self.get_semantic_judge_llm_config()
                if resolved_judge is not None:
                    self.llm.semantic_judge = resolved_judge
            except Exception as exc:
                logger.debug(f"Deferred semantic_judge sync (missing key/config): {exc}")

        return self

    def get_semantic_judge_llm_config(self) -> Optional[LLMInstanceConfig]:
        """Resolve independent semantic_judge LLMInstanceConfig if configured."""
        spec = self.semantic_judge
        if spec is None:
            llm_cfg = getattr(self, "llm", None) or getattr(
                getattr(self, "syntactic_optimization", None), "llm", None
            )
            return getattr(llm_cfg, "semantic_judge", None)
        if isinstance(spec, LLMInstanceConfig):
            return spec
        if hasattr(spec, "to_instance_config"):
            from ae.core.config.llm_settings import GeminiInstanceConfig, resolve_env_api_key

            resolved_spec = spec.model_copy(deep=True)
            if (
                resolved_spec.provider == "api"
                and resolved_spec.api is not None
                and resolved_spec.api.api_key is None
            ):
                env_key = resolve_env_api_key(
                    resolved_spec.provider,
                    model=resolved_spec.model,
                    base_url=resolved_spec.api.base_url,
                    fallback_openrouter_key=(
                        self.openrouter_api_key.get_secret_value()
                        if self.openrouter_api_key is not None
                        else None
                    ),
                    fallback_gemini_key=(
                        self.gemini_api_key.get_secret_value()
                        if self.gemini_api_key is not None
                        else None
                    ),
                )
                if env_key:
                    resolved_spec.api.api_key = SecretStr(env_key)
            elif resolved_spec.provider == "gemini":
                if resolved_spec.gemini is None:
                    resolved_spec.gemini = GeminiInstanceConfig()
                if resolved_spec.gemini.api_key is None:
                    env_key = resolve_env_api_key(
                        resolved_spec.provider,
                        model=resolved_spec.model,
                        fallback_gemini_key=(
                            self.gemini_api_key.get_secret_value()
                            if self.gemini_api_key is not None
                            else None
                        ),
                    )
                    if env_key:
                        resolved_spec.gemini.api_key = SecretStr(env_key)
            return resolved_spec.to_instance_config(
                api_client=StageApiClientConfig(timeout=120, max_retries=5, rate_limit_delay=1.0),
                enable_cache=False,
            )
        return None

    def apply_dataset(
        self,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
    ) -> "Settings":
        """Resolve and synchronize dataset-isolated paths across sub-configs."""
        if self._base_paths is None:
            self._base_paths = self.paths.model_copy(deep=True)
        base_paths = self._base_paths

        base_dir: Optional[Path] = None
        if self.config_path is not None:
            if self.config_path.name == "config" or (self.config_path.parent / "data").is_dir():
                base_dir = self.config_path.parent
        if base_dir is None:
            inferred = base_paths._infer_project_root()
            if inferred is not None:
                base_dir = inferred
            elif base_paths.ingestion_dir.is_absolute() or base_paths.schema_file.is_absolute():
                base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent

        if dataset is None and dataset_root is None:
            resolved = base_paths.resolve_dataset(
                dataset=self.paths.dataset,
                dataset_root=self.paths.dataset_root,
                base_dir=base_dir,
            )
        else:
            clean_base = base_paths.model_copy(update={"dataset": None, "dataset_root": None})
            resolved = clean_base.resolve_dataset(
                dataset=dataset,
                dataset_root=dataset_root,
                base_dir=base_dir,
            )
        if resolved.dataset is None and resolved.dataset_root is None:
            self._sync_visual_domain_profile_from_schema()
            return self

        self.paths = resolved
        if self.ingestion is not None:
            self.ingestion.ingestion_dir = resolved.ingestion_dir
        self._sync_visual_domain_profile_from_schema()
        if (
            self.semantic_optimization is not None
            and self.semantic_optimization.execution is not None
        ):
            sem_dir = resolved.generated_prompt_file.parent
            self.semantic_optimization.execution.artifacts_dir = sem_dir
            self.semantic_optimization.execution.corrected_gt_file = (
                sem_dir / "ground_truth_corrected.csv"
            )
        return self

    # Infrastructure settings from environment variables only
    mlflow_tracking_uri: Optional[str] = Field(
        default=None,
        description="MLflow tracking URI (from MLFLOW_TRACKING_URI env var)"
    )
    dspy_cache_dir: Optional[str] = Field(
        default=None,
        description="DSPy cache directory (from DSPY_CACHE_DIR env var)"
    )

    # API keys for non-Ollama providers (read from env vars)
    gemini_api_key: Optional[SecretStr] = Field(
        default=None,
        description="Google Gemini API key (from GEMINI_API_KEY env var)"
    )
    openai_api_key: Optional[SecretStr] = Field(
        default=None,
        description="OpenAI API key (from OPENAI_API_KEY env var)"
    )
    anthropic_api_key: Optional[SecretStr] = Field(
        default=None,
        description="Anthropic API key (from ANTHROPIC_API_KEY env var)"
    )
    openrouter_api_key: Optional[SecretStr] = Field(
        default=None,
        description="OpenRouter API key (from OPENROUTER_API_KEY env var)"
    )

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=()
    )

    @field_validator("mlflow_tracking_uri", mode="before")
    @classmethod
    def resolve_mlflow_path(cls, v: Optional[str]) -> Optional[str]:
        """Resolve relative MLflow SQLite path to absolute."""
        if not v:
            return None

        if v.startswith("sqlite:///") and not v.startswith("sqlite:////"):
            db_filename = v.replace("sqlite:///", "", 1)
            project_root = Path(__file__).resolve().parent.parent.parent.parent.parent
            db_path = project_root / db_filename
            return f"sqlite:///{db_path}"

        return v

    @field_validator("*", mode="before")
    @classmethod
    def validate_not_empty(cls, v: Any) -> Any:
        """Validate that string values are not empty strings."""
        if isinstance(v, str) and v.strip() == "":
            return None
        return v

    def __repr__(self) -> str:
        """Safe representation that hides sensitive fields."""
        safe_fields = {}
        sensitive_patterns = ("api_key", "secret", "password", "token", "key")

        for field_name, value in self.__dict__.items():
            if any(pattern in field_name.lower() for pattern in sensitive_patterns):
                safe_fields[field_name] = "***REDACTED***" if value is not None else None
            else:
                safe_fields[field_name] = value

        return f"{self.__class__.__name__}({safe_fields})"

    @classmethod
    def load(
        cls,
        config_path: Optional[Union[str, Path]] = None,
        load_env_file: bool = True,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
    ) -> "Settings":
        """Load settings from modular YAML configuration directory."""
        config_data = load_settings(config_path=config_path, load_env_file=load_env_file)
        resolved_config_path: Optional[Path] = None
        if config_path is not None:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
            cfg_p = Path(config_path)
            resolved_config_path = cfg_p if cfg_p.is_absolute() else (base_dir / cfg_p)
        settings = cls(**config_data, config_path=resolved_config_path)
        if dataset is not None or dataset_root is not None:
            settings.apply_dataset(dataset=dataset, dataset_root=dataset_root)
        return settings

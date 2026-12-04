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

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from ae.core.config.llm_settings import (
    KNOWN_OPENROUTER_PROVIDERS,
    ApiConfig,
    LLMConfig,
    LLMInstanceConfig,
    OllamaConfig,
    OllamaStudentConfig,
    OllamaTeacherConfig,
    OpenRouterServiceProviderPreferences,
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
    ingestion: IngestionConfig
    syntactic_optimization: SyntacticOptimizationConfig
    extraction: ExtractionConfig
    cache: CacheConfig
    circuit_breaker: CircuitBreakerConfig
    semantic_optimization: SemanticOptimizationConfig = Field(default_factory=SemanticOptimizationConfig)
    config_path: Optional[Path] = Field(
        default=None,
        exclude=True,
        description="Configuration directory path used to load these settings",
    )

    @model_validator(mode="after")
    def sync_settings(self) -> "Settings":
        """Sync cross-config settings and legacy fallbacks."""
        if self.ingestion and self.paths and getattr(self.ingestion, "ingestion_dir", None) is None:
            self.ingestion.ingestion_dir = self.paths.ingestion_dir

        # Sync llm between root and syntactic_optimization.llm for backward compatibility
        if self.syntactic_optimization and getattr(self.syntactic_optimization, "llm", None) is not None:
            if self.llm is None:
                self.llm = self.syntactic_optimization.llm
        elif self.llm is not None and self.syntactic_optimization:
            self.syntactic_optimization.llm = self.llm

        if self.semantic_optimization is None:
            self.semantic_optimization = SemanticOptimizationConfig()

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
    ) -> "Settings":
        """Load settings from modular YAML configuration directory."""
        config_data = load_settings(config_path=config_path, load_env_file=load_env_file)
        resolved_config_path: Optional[Path] = None
        if config_path is not None:
            base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent
            cfg_p = Path(config_path)
            resolved_config_path = cfg_p if cfg_p.is_absolute() else (base_dir / cfg_p)
        return cls(**config_data, config_path=resolved_config_path)

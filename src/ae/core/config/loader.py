"""Loader utility for application settings."""

import logging
import os
from pathlib import Path
from typing import Any, Optional, TypeGuard, Union

import yaml

logger = logging.getLogger(__name__)


def _deep_update(base_dict: dict, update_with: dict) -> None:
    """Recursively update a dictionary with another dictionary.

    Args:
        base_dict: The dictionary to update.
        update_with: The dictionary to update with.
    """
    for k, v in update_with.items():
        if isinstance(v, dict) and k in base_dict and isinstance(base_dict[k], dict):
            _deep_update(base_dict[k], v)
        else:
            base_dict[k] = v


def _resolve_paths(config_data: dict, base_dir: Path) -> dict:
    """Resolve explicit path values relative to project root.

    Only values inside the ``paths`` section (excluding ``dataset``) and explicit
    path-valued configuration keys (e.g. ``artifacts_dir``, ``corrected_gt_file``,
    ``ingestion_dir``, ``*_dir``, ``*_file``, ``*_path``) are resolved relative
    to ``base_dir``. Absolute paths and HTTP(S) URLs are left unchanged.

    Args:
        config_data: Configuration dictionary.
        base_dir: Project root directory.

    Returns:
        Configuration dictionary with resolved paths.
    """
    explicit_path_keys = {
        "artifacts_dir",
        "corrected_gt_file",
        "ingestion_dir",
        "ground_truth_file",
        "splits_file",
        "schema_file",
        "baseline_prompt_file",
        "generated_prompt_file",
        "generated_schema_file",
        "chart_prompt_file",
        "initial_instruction_file",
        "pdf_dir",
        "agents_dir",
        "extracted_dir",
        "config_dir",
        "dataset_root",
    }

    def is_explicit_path_key(key: str, *, in_paths: bool) -> bool:
        if in_paths:
            return key != "dataset"
        return key in explicit_path_keys or key.endswith(("_dir", "_file", "_path"))

    def resolve_value(value: Any) -> Any:
        """Resolve a single path string if it is non-empty, relative, and not a URL."""
        if not isinstance(value, str):
            return value
        stripped = value.strip()
        if not stripped or stripped.startswith(("http://", "https://")):
            return value
        path = Path(stripped)
        if not path.is_absolute():
            return str(base_dir / path)
        return value

    def process_dict(d: dict[str, Any], *, in_paths: bool = False) -> dict[str, Any]:
        """Recursively process dictionary."""
        result: dict[str, Any] = {}
        for k, v in d.items():
            key_in_paths = in_paths and k != "dataset"
            if isinstance(v, dict):
                result[k] = process_dict(v, in_paths=(in_paths or k == "paths"))
            elif isinstance(v, list):
                if is_explicit_path_key(k, in_paths=key_in_paths):
                    result[k] = [
                        resolve_value(item) if isinstance(item, str) else item
                        for item in v
                    ]
                else:
                    result[k] = list(v)
            elif isinstance(v, str):
                if is_explicit_path_key(k, in_paths=key_in_paths):
                    result[k] = resolve_value(v)
                else:
                    result[k] = v
            else:
                result[k] = v
        return result

    return process_dict(config_data)


def _apply_env_overrides(config_data: dict) -> None:
    (
        "Apply environment variable overrides to config data.\n"
        "\n"
        "    Ollama URLs are read from environment variables only (NOT from YAML).\n"
        "    This method modifies config_data in place.\n"
        "\n"
        "    Note: Ollama URLs must be set in .env file. No fallback is provided.\n"
        "\n"
        "    Env vars applied:\n"
        "        - OLLAMA_STUDENT_BASE_URL: Student Ollama server URL (required when "
        "provider='ollama' for student)\n"
        "        - OLLAMA_TEACHER_BASE_URL: Teacher Ollama server URL (required when "
        "provider='ollama' for teacher)\n"
        "        - OLLAMA_EXTRACTION_BASE_URL: Extraction Ollama server URL\n"
        "        - OLLAMA_RE_BASE_URL: RE Ollama server URL\n"
        "\n"
        "    Args:\n"
        "        config_data: Configuration dictionary to update.\n"
        "\n"
        "    Raises:\n"
        "        ValueError: If required Ollama URL is not set in environment when "
        "provider='ollama'.\n"
        "    "
    )
    def _is_ollama(d: Any) -> TypeGuard[dict[str, Any]]:
        return isinstance(d, dict) and d.get("provider") == "ollama"

    ollama_student_url = os.getenv("OLLAMA_STUDENT_BASE_URL")
    ollama_teacher_url = os.getenv("OLLAMA_TEACHER_BASE_URL")
    ollama_extraction_url = os.getenv("OLLAMA_EXTRACTION_BASE_URL") or ollama_student_url
    ollama_semantic_url = (
        os.getenv("OLLAMA_SEMANTIC_OPTIMIZATION_BASE_URL")
        or os.getenv("OLLAMA_RE_BASE_URL")
        or ollama_teacher_url
    )
    ollama_visual_extractor_url = os.getenv("OLLAMA_VISUAL_EXTRACTOR_BASE_URL")

    # 1. Syntactic prompt optimization student & teacher
    opt_llm = config_data.get("syntactic_optimization", {}).get("llm", {})
    if _is_ollama(opt_llm.get("student")):
        if not ollama_student_url or not ollama_student_url.strip():
            raise ValueError(
                "OLLAMA_STUDENT_BASE_URL environment variable must be set in .env file when "
                "provider='ollama' for student"
            )
        opt_llm["student"].setdefault("ollama", {})["ollama_base_url"] = ollama_student_url.strip()

    if _is_ollama(opt_llm.get("teacher")):
        if not ollama_teacher_url or not ollama_teacher_url.strip():
            raise ValueError(
                "OLLAMA_TEACHER_BASE_URL environment variable must be set in .env file when "
                "provider='ollama' for teacher"
            )
        opt_llm["teacher"].setdefault("ollama", {})["ollama_base_url"] = ollama_teacher_url.strip()

    ollama_judge_url = os.getenv("OLLAMA_SEMANTIC_JUDGE_BASE_URL") or ollama_student_url
    if _is_ollama(opt_llm.get("semantic_judge")):
        if not ollama_judge_url or not ollama_judge_url.strip():
            raise ValueError(
                "OLLAMA_SEMANTIC_JUDGE_BASE_URL or OLLAMA_STUDENT_BASE_URL environment variable "
                "must be set when provider='ollama' for semantic_judge"
            )
        opt_llm["semantic_judge"].setdefault("ollama", {})["ollama_base_url"] = (
            ollama_judge_url.strip()
        )

    # 2. Extraction model and optional agent_llm / repair_llm
    ext_cfg = config_data.get("extraction", {})
    ext_model = ext_cfg.get("model", {})
    if _is_ollama(ext_model):
        if not ollama_extraction_url or not ollama_extraction_url.strip():
            raise ValueError(
                "OLLAMA_EXTRACTION_BASE_URL or OLLAMA_STUDENT_BASE_"
                "URL environment variable must be set in .env file when provider='ollama' for "
                "extraction"
            )
        ext_model.setdefault("ollama", {})["ollama_base_url"] = ollama_extraction_url.strip()

    ext_exec = ext_cfg.get("execution", {}) if isinstance(ext_cfg, dict) else {}
    for opt_key in ("agent_llm", "repair_llm"):
        opt_spec = ext_exec.get(opt_key) if isinstance(ext_exec, dict) else None
        if _is_ollama(opt_spec):
            if not ollama_extraction_url or not ollama_extraction_url.strip():
                raise ValueError(
                    "OLLAMA_EXTRACTION_BASE_URL or OLLAMA_STUDENT_BASE_URL environment variable "
                    f"must be set when provider='ollama' for extraction.{opt_key}"
                )
            opt_spec.setdefault("ollama", {})["ollama_base_url"] = ollama_extraction_url.strip()

    # 3. Semantic prompt optimization model and optional tier_4a_model
    sem_cfg = config_data.get("semantic_optimization", {})
    sem_model = sem_cfg.get("model", {})
    if _is_ollama(sem_model):
        if not ollama_semantic_url or not ollama_semantic_url.strip():
            raise ValueError(
                "OLLAMA_SEMANTIC_OPTIMIZATION_BASE_URL or OLLAMA_TEACHER_BASE_URL environment "
                "variable must be set in .env file when provider='ollama' for semantic optimization"
            )
        sem_model.setdefault("ollama", {})["ollama_base_url"] = ollama_semantic_url.strip()

    tier_4a = sem_cfg.get("tier_4a_model") if isinstance(sem_cfg, dict) else None
    if _is_ollama(tier_4a):
        if not ollama_semantic_url or not ollama_semantic_url.strip():
            raise ValueError(
                "OLLAMA_SEMANTIC_OPTIMIZATION_BASE_URL or OLLAMA_TEACHER_BASE_URL environment "
                "variable must be set when provider='ollama' for tier_4a_model"
            )
        tier_4a.setdefault("ollama", {})["ollama_base_url"] = ollama_semantic_url.strip()

    # 3b. Top-level independent semantic_judge
    top_judge = config_data.get("semantic_judge")
    if _is_ollama(top_judge):
        if not ollama_judge_url or not ollama_judge_url.strip():
            raise ValueError(
                "OLLAMA_SEMANTIC_JUDGE_BASE_URL or OLLAMA_STUDENT_BASE_URL environment variable "
                "must be set when provider='ollama' for semantic_judge"
            )
        top_judge.setdefault("ollama", {})["ollama_base_url"] = ollama_judge_url.strip()

    # 4. Legacy root llm container
    legacy_llm = config_data.get("llm", {})
    if _is_ollama(legacy_llm.get("student")):
        if not ollama_student_url or not ollama_student_url.strip():
            raise ValueError(
                "OLLAMA_STUDENT_BASE_URL environment variable must be set in .env file when "
                "provider='ollama' for student"
            )
        legacy_llm["student"].setdefault("ollama", {})["ollama_base_url"] = (
            ollama_student_url.strip()
        )

    if _is_ollama(legacy_llm.get("teacher")):
        if not ollama_teacher_url or not ollama_teacher_url.strip():
            raise ValueError(
                "OLLAMA_TEACHER_BASE_URL environment variable must be set in .env file when "
                "provider='ollama' for teacher"
            )
        legacy_llm["teacher"].setdefault("ollama", {})["ollama_base_url"] = (
            ollama_teacher_url.strip()
        )

    if _is_ollama(legacy_llm.get("semantic_judge")):
        if not ollama_judge_url or not ollama_judge_url.strip():
            raise ValueError(
                "OLLAMA_SEMANTIC_JUDGE_BASE_URL or OLLAMA_STUDENT_BASE_URL environment variable "
                "must be set when provider='ollama' for semantic_judge"
            )
        legacy_llm["semantic_judge"].setdefault("ollama", {})["ollama_base_url"] = (
            ollama_judge_url.strip()
        )

    if _is_ollama(legacy_llm.get("visual_extractor")) or _is_ollama(legacy_llm.get("ingestor")):
        if not ollama_visual_extractor_url or not ollama_visual_extractor_url.strip():
            raise ValueError(
                "OLLAMA_VISUAL_EXTRACTOR_BASE_URL environment variable must be set in .env file "
                "when provider='ollama' for visual_extractor"
            )
        for key in ("visual_extractor", "ingestor"):
            if key in legacy_llm:
                legacy_llm[key].setdefault("ollama", {})["ollama_base_url"] = (
                    ollama_visual_extractor_url.strip()
                )


def _apply_api_keys(config_data: dict) -> None:
    """Apply API keys from environment variables to api config.

    API keys are read from environment variables and injected into the
    LLM component configurations.
    """
    from ae.core.config.llm_settings import resolve_env_api_key

    openai_key = os.getenv("OPENAI_API_KEY")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY")
    gemini_key = os.getenv("GEMINI_API_KEY")
    openrouter_key = os.getenv("OPENROUTER_API_KEY")

    logger.debug(
        f"API keys from env - OpenAI: {'SET' if openai_key else 'NOT SET'}, "
        f"Anthropic: {'SET' if anthropic_key else 'NOT SET'}, "
        f"Gemini: {'SET' if gemini_key else 'NOT SET'}, "
        f"OpenRouter: {'SET' if openrouter_key else 'NOT SET'}"
    )

    def apply_key_to_component(component_data: dict, component_name: str) -> None:
        provider = component_data.get("provider")
        if provider == "gemini":
            if gemini_key:
                if "gemini" not in component_data or not isinstance(component_data["gemini"], dict):
                    component_data["gemini"] = {}
                if not component_data["gemini"].get("api_key"):
                    component_data["gemini"]["api_key"] = gemini_key
                logger.debug(f"Using Gemini API key for {component_name}")
            return

        if provider != "api":
            return

        model_name = component_data.get("model", "")
        raw_api = component_data.get("api")
        if "api" in component_data and not isinstance(raw_api, dict):
            raw_api = {}
            component_data["api"] = raw_api
        api_config = raw_api if isinstance(raw_api, dict) else {}
        base_url = api_config.get("base_url")

        api_key = resolve_env_api_key(
            provider,
            model=model_name,
            base_url=base_url,
        )

        if api_key:
            if isinstance(component_data.get("api"), dict):
                if not component_data["api"].get("api_key"):
                    component_data["api"]["api_key"] = api_key
                key_source = "Unknown"
                if api_key == openrouter_key:
                    key_source = "OpenRouter"
                elif api_key == openai_key:
                    key_source = "OpenAI"
                elif api_key == anthropic_key:
                    key_source = "Anthropic"
                elif api_key == gemini_key:
                    key_source = "Gemini"
                else:
                    key_source = "HuggingFace"

                source_info = f"base_url: {base_url}" if base_url else f"model: {model_name}"
                logger.debug(
                    f"Using {key_source} API key for {component_name}: {model_name} ({source_info})"
                )
            else:
                logger.warning(
                    f"No api section in YAML for {component_name}: {model_name}, skipping API key "
                    "injection"
                )
        else:
            logger.warning(f"No API key found for {component_name}: {model_name}")

    # Syntactic prompt optimization models (student / teacher / semantic_judge)
    if "syntactic_optimization" in config_data and "llm" in config_data["syntactic_optimization"]:
        opt_llm = config_data["syntactic_optimization"]["llm"]
        if isinstance(opt_llm.get("student"), dict):
            apply_key_to_component(opt_llm["student"], "syntactic_optimization.student")
        if isinstance(opt_llm.get("teacher"), dict):
            apply_key_to_component(opt_llm["teacher"], "syntactic_optimization.teacher")
        if isinstance(opt_llm.get("semantic_judge"), dict):
            apply_key_to_component(
                opt_llm["semantic_judge"], "syntactic_optimization.semantic_judge"
            )

    # Extraction model and optional agent_llm / repair_llm
    if "extraction" in config_data and isinstance(config_data["extraction"], dict):
        ext_cfg = config_data["extraction"]
        if isinstance(ext_cfg.get("model"), dict):
            apply_key_to_component(ext_cfg["model"], "extraction.model")
        ext_exec = ext_cfg.get("execution")
        if isinstance(ext_exec, dict):
            for opt_key in ("agent_llm", "repair_llm"):
                if isinstance(ext_exec.get(opt_key), dict):
                    apply_key_to_component(ext_exec[opt_key], f"extraction.{opt_key}")

    # Semantic prompt optimization model and optional tier_4a_model
    if "semantic_optimization" in config_data and isinstance(
        config_data["semantic_optimization"], dict
    ):
        sem_cfg = config_data["semantic_optimization"]
        if isinstance(sem_cfg.get("model"), dict):
            apply_key_to_component(sem_cfg["model"], "semantic_optimization.model")
        if isinstance(sem_cfg.get("tier_4a_model"), dict):
            apply_key_to_component(sem_cfg["tier_4a_model"], "semantic_optimization.tier_4a_model")

    # Top-level independent semantic_judge
    if isinstance(config_data.get("semantic_judge"), dict):
        apply_key_to_component(config_data["semantic_judge"], "semantic_judge")

    # Legacy llm container
    if "llm" in config_data and isinstance(config_data["llm"], dict):
        legacy_llm = config_data["llm"]
        if isinstance(legacy_llm.get("visual_extractor"), dict):
            apply_key_to_component(legacy_llm["visual_extractor"], "visual_extractor")
        if isinstance(legacy_llm.get("ingestor"), dict):
            apply_key_to_component(legacy_llm["ingestor"], "ingestor")
        if isinstance(legacy_llm.get("student"), dict):
            apply_key_to_component(legacy_llm["student"], "student")
        if isinstance(legacy_llm.get("teacher"), dict):
            apply_key_to_component(legacy_llm["teacher"], "teacher")
        if isinstance(legacy_llm.get("semantic_judge"), dict):
            apply_key_to_component(legacy_llm["semantic_judge"], "semantic_judge")


def load_settings(
    config_path: Optional[Union[str, Path]] = None,
    load_env_file: bool = True,
) -> dict[str, Any]:
    """Load settings data dictionary from modular YAML configuration directory.

    Args:
        config_path: Path to configuration directory. Defaults to root config/ directory.
        load_env_file: Whether to load .env file. Default is True.

    Returns:
        dict: Loaded and processed settings dict.
    """
    base_dir = Path(__file__).resolve().parent.parent.parent.parent.parent

    if config_path is None:
        config_path = base_dir / "config"
    else:
        config_path = Path(config_path)
        if not config_path.is_absolute():
            config_path = base_dir / config_path

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration directory not found: {config_path}")

    if not config_path.is_dir():
        raise ValueError(f"Configuration path must be a directory: {config_path}")

    if load_env_file:
        from dotenv import load_dotenv
        env_file = base_dir / ".env"
        if env_file.exists():
            load_dotenv(env_file)
            logger.info(f"Loaded environment variables from {env_file}")

    yaml_files = sorted(
        [p for p in config_path.glob("*.yaml")] + [p for p in config_path.glob("*.yml")]
    )
    if not yaml_files:
        raise FileNotFoundError(f"No YAML configuration files found in: {config_path}")

    config_data: dict[str, Any] = {}
    for file_path in yaml_files:
        if file_path.name in ("visual_pipeline.yaml", "schema.yaml"):
            continue
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                file_data = yaml.safe_load(f) or {}
            _deep_update(config_data, file_data)
            logger.info(f"Loaded config chunk from {file_path}")
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration from {file_path}: {e}") from e

    config_data = _resolve_paths(config_data, base_dir)



    _apply_env_overrides(config_data)
    _apply_api_keys(config_data)

    # Configuration version check and migration
    version = config_data.get("version")
    if version is None:
        logger.warning(
            "Configuration version is missing. Automatically upgrading to version 1 schema."
        )
        config_data["version"] = 1
    else:
        try:
            version = int(version)
        except ValueError as e:
            raise ValueError(
                f"Invalid configuration version: {version}. Version must be an integer."
            ) from e

        if version < 1:
            logger.info(f"Upgrading configuration schema from version {version} to 1")
            config_data["version"] = 1
        elif version > 1:
            raise ValueError(
                f"Configuration version {version} is newer than supported version 1. "
                "Please downgrade configuration or upgrade the application."
            )

    return config_data

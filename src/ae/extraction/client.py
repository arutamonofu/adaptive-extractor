"""Extraction client for handling LLM interactions during extraction."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Union

import dspy
from langchain_core.language_models.chat_models import BaseChatModel

from ae.core.config.llm_settings import LLMInstanceConfig
from ae.core.config.optimization_settings import CircuitBreakerConfig, ExtractionConfig
from ae.core.llm.factory import create_chat_model
from ae.core.llm.history_logger import (
    ExtractionHistoryCallbackHandler,
    LLMHistoryRecorder,
)
from ae.core.llm.provider import DSPyLMAdapter, LMProvider, create_lm

logger = logging.getLogger(__name__)


class ExtractionClient:
    """Dedicated LLM client for batch and interactive data extraction."""

    def __init__(
        self,
        config: Union[ExtractionConfig, LLMInstanceConfig],
        circuit_breaker_config: Optional[CircuitBreakerConfig] = None,
        enable_circuit_breaker: bool = True,
        save_llm_history: Optional[bool] = None,
        config_path: Optional[Union[str, Path]] = None,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
        pdf_dir: Optional[Union[str, Path]] = None,
        ingestion_dir: Optional[Union[str, Path]] = None,
    ) -> None:
        """Initialize ExtractionClient.

        Args:
            config: ExtractionConfig or pre-built LLMInstanceConfig.
            circuit_breaker_config: Optional circuit breaker configuration.
            enable_circuit_breaker: Whether to wrap LLM calls with circuit breaker.
            save_llm_history: Optional override controlling LLM history logging.
            config_path: Optional configuration directory path for downstream settings.
            dataset: Optional dataset profile name for isolated paths.
            dataset_root: Optional dataset root directory.
            pdf_dir: Optional resolved PDF directory.
            ingestion_dir: Optional resolved ingestion directory.
        """
        self.config_path: Optional[Path] = Path(config_path) if config_path else None
        self.dataset: Optional[str] = dataset
        self.dataset_root: Optional[Path] = Path(dataset_root) if dataset_root else None
        self.pdf_dir: Optional[Path] = Path(pdf_dir) if pdf_dir else None
        self.ingestion_dir: Optional[Path] = Path(ingestion_dir) if ingestion_dir else None
        self.extraction_config: Optional[ExtractionConfig]
        if isinstance(config, ExtractionConfig):
            self.extraction_config = config
            self.llm_config = config.get_llm_config()
            default_save_history = bool(config.save_llm_history)
        else:
            self.extraction_config = None
            self.llm_config = config
            default_save_history = True

        self.save_llm_history: bool = (
            default_save_history if save_llm_history is None else bool(save_llm_history)
        )
        self.circuit_breaker_config = circuit_breaker_config
        self.enable_circuit_breaker = enable_circuit_breaker

        self._chat_model: Optional[BaseChatModel] = None
        self._agent_chat_model: Optional[BaseChatModel] = None
        self._repair_chat_model: Optional[BaseChatModel] = None
        self._lm_provider: Optional[LMProvider] = None
        self._dspy_adapter: Optional[DSPyLMAdapter] = None
        self._lm_provider_hooked: bool = False

        self._history_recorder: Optional[LLMHistoryRecorder] = (
            LLMHistoryRecorder() if self.save_llm_history else None
        )
        self._billing_recorder: LLMHistoryRecorder = (
            self._history_recorder
            if self._history_recorder is not None
            else LLMHistoryRecorder(max_in_memory_entries=1)
        )
        self._callback_handler: Optional[ExtractionHistoryCallbackHandler] = None
        self._billing_callback_handler: Optional[ExtractionHistoryCallbackHandler] = None

    @classmethod
    def from_settings(
        cls,
        settings: Any,
        *,
        dataset: Optional[str] = None,
        dataset_root: Optional[Union[str, Path]] = None,
        pdf_dir: Optional[Union[str, Path]] = None,
        ingestion_dir: Optional[Union[str, Path]] = None,
    ) -> "ExtractionClient":
        """Instantiate ExtractionClient directly from application Settings."""
        paths = getattr(settings, "paths", None)
        return cls(
            config=settings.extraction,
            circuit_breaker_config=settings.circuit_breaker,
            config_path=getattr(settings, "config_path", None),
            dataset=(
                dataset
                if dataset is not None
                else (getattr(paths, "dataset", None) if paths is not None else None)
            ),
            dataset_root=(
                dataset_root
                if dataset_root is not None
                else (getattr(paths, "dataset_root", None) if paths is not None else None)
            ),
            pdf_dir=(
                pdf_dir
                if pdf_dir is not None
                else (getattr(paths, "pdf_dir", None) if paths is not None else None)
            ),
            ingestion_dir=(
                ingestion_dir
                if ingestion_dir is not None
                else (getattr(paths, "ingestion_dir", None) if paths is not None else None)
            ),
        )

    @property
    def model(self) -> str:
        """Return target model identifier."""
        return self.llm_config.model

    @property
    def provider(self) -> str:
        """Return provider type (gemini, api, ollama)."""
        return self.llm_config.provider

    @property
    def history_recorder(self) -> Optional[LLMHistoryRecorder]:
        """Return the active LLMHistoryRecorder when save_llm_history is enabled."""
        return self._history_recorder

    def get_callback_handler(self) -> Optional[ExtractionHistoryCallbackHandler]:
        """Get or lazily initialize the LangChain history callback handler."""
        if not self.save_llm_history or self._history_recorder is None:
            return None
        if self._callback_handler is None:
            self._callback_handler = ExtractionHistoryCallbackHandler(self._history_recorder)
        return self._callback_handler

    def _get_effective_callback_handler(self) -> ExtractionHistoryCallbackHandler:
        """Return active callback handler for disk logging or lightweight billing tracking."""
        if self.save_llm_history and self._history_recorder is not None:
            if self._callback_handler is None:
                self._callback_handler = ExtractionHistoryCallbackHandler(self._history_recorder)
            return self._callback_handler
        if self._billing_callback_handler is None:
            self._billing_callback_handler = ExtractionHistoryCallbackHandler(
                self._billing_recorder
            )
        return self._billing_callback_handler

    def _record_lm_provider_entry(self, entry: Dict[str, Any]) -> None:
        self._billing_recorder.record(entry)

    def _attach_lm_provider_hook(self, provider: Any) -> None:
        if hasattr(provider, "set_history_hook") and callable(provider.set_history_hook):
            provider.set_history_hook(self._record_lm_provider_entry)
            self._lm_provider_hooked = True

    def get_cost_summary(self) -> Dict[str, Any]:
        """Return accumulated USD cost and token usage across all client calls."""
        return self._billing_recorder.get_cost_summary()

    def get_doc_cost(self, doc_id: str) -> float:
        """Return accumulated USD cost recorded for ``doc_id``."""
        return self._billing_recorder.get_doc_cost(doc_id)

    def start_history_session(
        self,
        output_dir: Path,
        timestamp: Optional[str] = None,
    ) -> Optional[Path]:
        """Start incremental JSONL history streaming into output_dir if enabled."""
        if not self.save_llm_history or self._history_recorder is None:
            return None
        if self._history_recorder.is_streaming:
            return self._history_recorder.stream_path
        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"extraction_{timestamp}.jsonl"
        stream_path = self._history_recorder.start_stream(output_path)
        if self._lm_provider is not None and not self._lm_provider_hooked:
            self._attach_lm_provider_hook(self._lm_provider)
        return stream_path

    def get_chat_model(self) -> BaseChatModel:
        """Get or lazily initialize LangChain BaseChatModel."""
        if self._chat_model is None:
            logger.info(
                f"Initializing Extraction ChatModel: {self.llm_config.model} "
                f"(provider={self.llm_config.provider})"
            )
            handler = self._get_effective_callback_handler()
            self._chat_model = create_chat_model(
                self.llm_config, callbacks=[handler], max_retries=1
            )
        return self._chat_model

    def _build_optional_chat_model(self, spec: Optional[Any]) -> Optional[BaseChatModel]:
        """Instantiate an optional BaseChatModel from ConfigurableModelSpec or LLMInstanceConfig."""
        if spec is None:
            return None
        if hasattr(spec, "to_instance_config"):
            api_client = getattr(self.extraction_config, "api_client", None)
            enable_cache = bool(getattr(self.extraction_config, "enable_cache", False))
            resolved_spec = spec
            from pydantic import SecretStr

            from ae.core.config.llm_settings import (
                ApiConfig,
                GeminiInstanceConfig,
                resolve_env_api_key,
            )

            base_api = getattr(self.llm_config, "api", None)
            base_api_key = getattr(base_api, "api_key", None) if base_api is not None else None
            base_url = getattr(base_api, "base_url", None) if base_api is not None else None
            base_gemini = getattr(self.llm_config, "gemini", None)
            base_gemini_key = (
                getattr(base_gemini, "api_key", None) if base_gemini is not None else None
            )
            base_provider = str(getattr(self.llm_config, "provider", "") or "").strip().lower()
            spec_provider = str(getattr(spec, "provider", "") or "").strip().lower()

            if spec_provider in ("api", "openrouter") and hasattr(spec, "model_copy"):
                spec_api = getattr(spec, "api", None)
                if spec_api is None:
                    default_max_tokens = (
                        getattr(base_api, "max_tokens", None)
                        or getattr(base_gemini, "max_output_tokens", None)
                        or 8192
                    )
                    inherited_base_url = base_url if spec_provider == base_provider else None
                    spec_api = ApiConfig(
                        max_tokens=int(default_max_tokens),
                        base_url=inherited_base_url,
                    )
                elif (
                    getattr(spec_api, "base_url", None) is None
                    and spec_provider == base_provider
                    and base_url
                    and hasattr(spec_api, "model_copy")
                ):
                    spec_api = spec_api.model_copy(update={"base_url": base_url})

                spec_base_url = getattr(spec_api, "base_url", None)
                if getattr(spec_api, "api_key", None) is None and hasattr(spec_api, "model_copy"):
                    if (
                        base_api_key is not None
                        and spec_provider == base_provider
                        and (base_url or "") == (spec_base_url or "")
                    ):
                        spec_api = spec_api.model_copy(update={"api_key": base_api_key})
                    else:
                        env_key = resolve_env_api_key(
                            spec_provider,
                            model=getattr(spec, "model", None),
                            base_url=spec_base_url,
                        )
                        if env_key:
                            spec_api = spec_api.model_copy(
                                update={"api_key": SecretStr(env_key)}
                            )
                resolved_spec = spec.model_copy(update={"api": spec_api})
            elif spec_provider == "gemini" and hasattr(spec, "gemini"):
                spec_gem = getattr(spec, "gemini", None)
                if (spec_gem is None or getattr(spec_gem, "api_key", None) is None) and hasattr(
                    spec, "model_copy"
                ):
                    resolved_gem_key = (
                        base_gemini_key
                        if base_provider == "gemini" and base_gemini_key is not None
                        else None
                    )
                    if resolved_gem_key is None:
                        env_key = resolve_env_api_key(
                            spec_provider,
                            model=getattr(spec, "model", None),
                        ) or os.getenv("GOOGLE_API_KEY")
                        if env_key:
                            resolved_gem_key = SecretStr(env_key)
                    if resolved_gem_key is not None:
                        if spec_gem is None:
                            resolved_spec = spec.model_copy(
                                update={"gemini": GeminiInstanceConfig(api_key=resolved_gem_key)}
                            )
                        elif hasattr(spec_gem, "model_copy"):
                            resolved_spec = spec.model_copy(
                                update={
                                    "gemini": spec_gem.model_copy(
                                        update={"api_key": resolved_gem_key}
                                    )
                                }
                            )
            inst_cfg = resolved_spec.to_instance_config(
                api_client=api_client,
                enable_cache=enable_cache,
            )
        else:
            inst_cfg = spec
        handler = self._get_effective_callback_handler()
        return create_chat_model(inst_cfg, callbacks=[handler], max_retries=1)

    def get_agent_chat_model(self) -> Optional[BaseChatModel]:
        """Get or lazily initialize optional ChatModel for agent tool-routing node."""
        if self._agent_chat_model is None and self.extraction_config is not None:
            spec = getattr(self.extraction_config, "agent_llm", None)
            if spec is not None:
                self._agent_chat_model = self._build_optional_chat_model(spec)
        return self._agent_chat_model

    def get_repair_chat_model(self) -> Optional[BaseChatModel]:
        """Get or lazily initialize optional ChatModel for local record repair."""
        if self._repair_chat_model is None and self.extraction_config is not None:
            spec = getattr(self.extraction_config, "repair_llm", None)
            if spec is not None:
                self._repair_chat_model = self._build_optional_chat_model(spec)
        return self._repair_chat_model

    def get_lm_provider(self) -> LMProvider:
        """Get or lazily initialize underlying LMProvider."""
        if self._lm_provider is None:
            logger.info(
                f"Initializing Extraction LMProvider: {self.llm_config.model} "
                f"(cache={self.llm_config.enable_cache})"
            )
            self._lm_provider = create_lm(
                self.llm_config,
                circuit_breaker_config=self.circuit_breaker_config,
                enable_circuit_breaker=self.enable_circuit_breaker,
                enable_cache=self.llm_config.enable_cache,
            )
            self._attach_lm_provider_hook(self._lm_provider)
        return self._lm_provider

    def get_dspy_adapter(self) -> DSPyLMAdapter:
        """Get or lazily initialize DSPy adapter for DSPy modules."""
        if self._dspy_adapter is None:
            self._dspy_adapter = DSPyLMAdapter(self.get_lm_provider())
        return self._dspy_adapter

    def configure_dspy(self) -> DSPyLMAdapter:
        """Configure DSPy global settings with this extraction LM."""
        adapter = self.get_dspy_adapter()
        dspy.settings.configure(lm=adapter)
        logger.info(f"DSPy configured with Extraction model: {self.model}")
        return adapter

    def save_history(
        self,
        output_dir: Path,
        timestamp: Optional[str] = None,
    ) -> int:
        """Flush or save extraction LLM interaction history to disk."""
        if not self.save_llm_history or self._history_recorder is None:
            return 0

        if self._history_recorder.is_streaming:
            if (
                self._lm_provider is not None
                and not self._lm_provider_hooked
                and getattr(self._lm_provider, "history", None)
            ):
                for entry in self._lm_provider.history:
                    self._history_recorder.record(entry)
                self._lm_provider_hooked = True
            self._history_recorder.close()
            count = self._history_recorder.recorded_count
            if count > 0:
                logger.info(
                    f"Saved {count} LLM calls to {self._history_recorder.stream_path}"
                )
            return count

        extra_entries = None
        if (
            self._lm_provider is not None
            and not self._lm_provider_hooked
            and getattr(self._lm_provider, "history", None)
        ):
            extra_entries = list(self._lm_provider.history)

        if timestamp is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_dir / f"extraction_{timestamp}.json"
        return self._history_recorder.save_json(output_path, extra_entries=extra_entries)

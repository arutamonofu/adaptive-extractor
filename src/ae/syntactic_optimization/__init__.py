"""Syntactic Prompt Optimization module for Adaptive Extractor.

This module handles syntactic prompt optimization (instructions and demonstrations)
using DSPy MIPROv2, along with dataset creation, validation, and experiment tracking.
"""

from .data_validator import DataValidator, ValidationResult
from .dataset_builder import DatasetBuilder
from .tracking import ExperimentTracker
from .use_case import (
    OptimizeAgentRequest,
    OptimizeAgentResponse,
    SyntacticOptimizationUseCase,
)

__all__ = [
    "DataValidator",
    "DatasetBuilder",
    "ExperimentTracker",
    "OptimizeAgentRequest",
    "OptimizeAgentResponse",
    "SyntacticOptimizationUseCase",
    "ValidationResult",
]

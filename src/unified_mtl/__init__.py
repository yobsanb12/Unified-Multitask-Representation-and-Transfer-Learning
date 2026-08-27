"""Unified multitask vision-language model (Bayisa et al., 2024)."""

from .config import ExperimentConfig, ModelConfig, TrainingConfig, load_config

__all__ = ["ExperimentConfig", "ModelConfig", "TrainingConfig", "load_config"]
__version__ = "0.2.0"

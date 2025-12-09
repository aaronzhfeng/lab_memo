"""
LabMemo Integration Module

Bridges the LabMemo framework with experimental pipelines.
"""

from .experiment_bridge import (
    ExperimentBridge,
    integrate_with_training,
    extract_concept_from_results,
)

__all__ = [
    "ExperimentBridge",
    "integrate_with_training",
    "extract_concept_from_results",
]


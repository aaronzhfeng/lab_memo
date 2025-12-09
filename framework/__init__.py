"""
LabMemo Framework

A concept-level memory framework for autonomous scientific discovery.

This package implements the Planner-Selector-Verifier architecture
described in the LabMemo paper, enabling:
- PS-style concept abstraction
- Additive memory (prevents catastrophic forgetting)
- Compositional generalization
- Safety verification

Example:
    from framework import MemoryStore, Concept, ConceptType, Planner, Verifier
    
    # Create memory store and components
    store = MemoryStore()
    planner = Planner(store)
    verifier = Verifier(store)
    
    # Store a concept
    concept = Concept(
        name="GradualHeating",
        concept_type=ConceptType.PROCEDURE,
        description="Heat substance gradually to target temperature",
    )
    store.write(concept)
    
    # Create and verify a plan
    plan = planner.create_plan("Heat the sample to 100C")
    result = verifier.verify_plan(plan)
"""

__version__ = "0.1.0"

from .core import (
    # Types
    ConceptType,
    Severity,
    ParameterType,
    TypedParameter,
    Constraint,
    ValidationResult,
    # Concepts
    Concept,
    SafetyRule,
    # Memory
    Query,
    RetrievalResult,
    MemoryStore,
)

from .architecture import (
    # Planner
    PlanStep,
    Plan,
    Planner,
    # Selector
    SelectionCriteria,
    SelectionResult,
    Selector,
    # Verifier
    VerificationLevel,
    Violation,
    VerificationResult,
    Verifier,
)

__all__ = [
    "__version__",
    # Types
    "ConceptType",
    "Severity",
    "ParameterType",
    "TypedParameter",
    "Constraint",
    "ValidationResult",
    # Concepts
    "Concept",
    "SafetyRule",
    # Memory
    "Query",
    "RetrievalResult",
    "MemoryStore",
    # Architecture
    "PlanStep",
    "Plan",
    "Planner",
    "SelectionCriteria",
    "SelectionResult",
    "Selector",
    "VerificationLevel",
    "Violation",
    "VerificationResult",
    "Verifier",
]


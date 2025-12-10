#!/usr/bin/env python
"""
LabMemo Framework - End-to-End Demo

This script demonstrates the complete LabMemo workflow:
1. Create memory store with safety rules
2. Store concepts from experimental results
3. Query and retrieve concepts
4. Create and verify execution plans
5. Simulate plans before execution
6. Distill new concepts from results

Run: python examples/demo.py
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from framework import (
    # Core
    MemoryStore, Concept, ConceptType, TypedParameter, ParameterType,
    # Architecture
    Planner, Selector, Verifier, SelectionCriteria,
    # Safety
)
from framework.operations import MemoryWriter, ExperimentTrace
from framework.safety import (
    load_rules_to_store, check_chemical_compatibility,
    DigitalTwin, SimulationState,
)
from framework.integration import ExperimentBridge


def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 60)
    print(f"  {text}")
    print("=" * 60)


def print_step(num: int, text: str):
    """Print a step indicator."""
    print(f"\n[Step {num}] {text}")
    print("-" * 40)


def main():
    print_header("LabMemo Framework - End-to-End Demo")
    
    # =========================================================================
    # Step 1: Initialize Memory Store with Safety Rules
    # =========================================================================
    print_step(1, "Initialize Memory Store")
    
    store = MemoryStore()
    num_rules = load_rules_to_store(store, domains=["physics", "chemistry"])
    
    print(f"✓ Created MemoryStore")
    print(f"✓ Loaded {num_rules} safety rules")
    print(f"  Store size: {store.size} concepts/rules")
    
    # =========================================================================
    # Step 2: Store Experimental Concepts
    # =========================================================================
    print_step(2, "Store Experimental Concepts")
    
    # Concept 1: Wave Speed Identification
    wave_concept = Concept(
        name="WaveSpeedIdentification",
        concept_type=ConceptType.PROCEDURE,
        inputs=[
            TypedParameter("wave_data", ParameterType.TENSOR,
                          description="Spatiotemporal wave observations"),
            TypedParameter("num_samples", ParameterType.INTEGER,
                          description="Number of training samples"),
        ],
        outputs=[
            TypedParameter("wave_speed", ParameterType.FLOAT,
                          description="Identified wave speed parameter"),
            TypedParameter("error_pct", ParameterType.FLOAT,
                          description="Prediction error percentage"),
        ],
        description="Identify wave speed from spatiotemporal data using neural operator",
        implementation="""
        1. Flatten spatiotemporal input to feature vector
        2. Pass through MLP encoder (128-64-32 hidden units)
        3. Output scalar wave speed prediction
        4. Validate against physical bounds [0.1, 10.0]
        """,
        relevance_cues=["wave", "speed", "identification", "inverse problem", "pde"],
        domain_tags=["physics", "wave equation"],
        confidence=0.96,
        source_experiment="L-Concept",
    )
    store.write(wave_concept)
    print(f"✓ Stored: {wave_concept.name}")
    
    # Concept 2: Sequential Learning with EWC
    ewc_concept = Concept(
        name="SequentialLearningEWC",
        concept_type=ConceptType.STRATEGY,
        inputs=[
            TypedParameter("model", ParameterType.ANY, description="Neural network"),
            TypedParameter("tasks", ParameterType.LIST, description="Task sequence"),
            TypedParameter("ewc_lambda", ParameterType.FLOAT, description="EWC strength"),
        ],
        outputs=[
            TypedParameter("trained_model", ParameterType.ANY),
            TypedParameter("retention_rate", ParameterType.FLOAT),
        ],
        description="Sequential learning with Elastic Weight Consolidation",
        relevance_cues=["continual learning", "forgetting", "ewc", "sequential"],
        domain_tags=["machine learning", "lifelong learning"],
        confidence=0.99,
        source_experiment="L-Forgetting",
    )
    store.write(ewc_concept)
    print(f"✓ Stored: {ewc_concept.name}")
    
    print(f"  Store now has {store.size} items")
    
    # =========================================================================
    # Step 3: Query and Retrieve Concepts
    # =========================================================================
    print_step(3, "Query and Retrieve Concepts")
    
    selector = Selector(store)
    
    # Query 1: Find wave-related concepts
    criteria = SelectionCriteria(
        query_text="identify wave parameters from data",
        domains=["physics"],
        top_k=3,
    )
    result = selector.select(criteria)
    
    print(f"Query: '{criteria.query_text}'")
    print(f"Found {len(result.concepts)} concepts:")
    for concept, score in zip(result.concepts, result.scores):
        print(f"  - {concept.name}: {score:.3f}")
    
    # Query 2: Find learning strategies
    criteria2 = SelectionCriteria(
        query_text="prevent forgetting during training",
        concept_types=[ConceptType.STRATEGY],
        top_k=3,
    )
    result2 = selector.select(criteria2)
    
    print(f"\nQuery: '{criteria2.query_text}'")
    print(f"Found {len(result2.concepts)} strategies:")
    for concept in result2.concepts:
        print(f"  - {concept.name}")
    
    # =========================================================================
    # Step 4: Create and Verify Plans
    # =========================================================================
    print_step(4, "Create and Verify Plans")
    
    planner = Planner(store)
    verifier = Verifier(store)
    
    # Create a plan
    plan = planner.create_plan(
        goal="Identify wave speed from new experimental measurements",
        domain="physics",
    )
    print(f"✓ Created plan: '{plan.goal}'")
    print(f"  Steps: {len(plan.steps)}")
    
    # Verify with safe parameters
    safe_context = {"wave_speed": 2.0, "damping": 0.1}
    result = verifier.verify_action("experiment", safe_context)
    print(f"\n✓ Verification (safe params): {result.summary()}")
    
    # Verify with unsafe parameters
    unsafe_context = {"wave_speed": 100.0, "damping": -0.5}
    result = verifier.verify_action("experiment", unsafe_context)
    print(f"✓ Verification (unsafe params): {result.summary()}")
    if result.violations:
        for v in result.violations[:2]:
            print(f"    - {v}")
    
    # =========================================================================
    # Step 5: Chemical Compatibility Check
    # =========================================================================
    print_step(5, "Safety: Chemical Compatibility")
    
    # Check safe combination
    safe_chemicals = ["water", "ethanol", "acetone"]
    warnings = check_chemical_compatibility(safe_chemicals)
    print(f"Chemicals: {safe_chemicals}")
    print(f"  Warnings: {len(warnings)} {'⚠️' if warnings else '✓ Safe'}")
    
    # Check dangerous combination
    dangerous_chemicals = ["bleach", "ammonia", "water"]
    warnings = check_chemical_compatibility(dangerous_chemicals)
    print(f"\nChemicals: {dangerous_chemicals}")
    print(f"  Warnings: {len(warnings)} ⚠️")
    for w in warnings:
        print(f"    - {w['chemicals']}: {w['reason']}")
    
    # =========================================================================
    # Step 6: Digital Twin Simulation
    # =========================================================================
    print_step(6, "Digital Twin Simulation")
    
    twin = DigitalTwin()
    
    # Simulate the plan
    initial_state = SimulationState(
        variables={"wave_data": "tensor[50,100,64]"},
        temperature=25.0,
        pressure=1.0,
    )
    
    sim_result = twin.simulate(plan, initial_state)
    print(f"✓ Simulation: {sim_result.status.value}")
    print(f"  Steps executed: {sim_result.steps_executed}")
    print(f"  Violations: {len(sim_result.violations)}")
    
    # =========================================================================
    # Step 7: Distill New Concepts from Results
    # =========================================================================
    print_step(7, "Distill Concepts from Experiment")
    
    writer = MemoryWriter(store)
    
    # Simulate an experiment trace
    trace = ExperimentTrace(
        name="wave_speed_exp_v2",
        description="Improved wave speed identification with larger dataset",
        inputs={
            "wave_data": "tensor[100,100,64]",
            "num_samples": 100,
            "learning_rate": 0.001,
        },
        outputs={
            "wave_speed": 2.0,
            "error_pct": 1.5,
            "training_time": 120.5,
        },
        steps=[
            "Load wave equation data",
            "Initialize MLP model",
            "Train for 300 epochs",
            "Evaluate on test set",
            "Report metrics",
        ],
        success=True,
        metrics={"accuracy": 0.985, "error": 1.5},
        domain="physics",
        tags=["wave", "improved"],
    )
    
    result = writer.distill(trace, auto_store=True)
    print(f"✓ Distilled {len(result.concepts)} concepts from experiment")
    for concept in result.concepts:
        print(f"  - {concept.name} ({concept.concept_type.value})")
    
    # =========================================================================
    # Final Summary
    # =========================================================================
    print_header("Summary")
    
    print(f"""
LabMemo Framework Demo Complete!

Final Store State:
  - Total items: {store.size}
  - Procedures: {len(store.get_by_type(ConceptType.PROCEDURE))}
  - Strategies: {len(store.get_by_type(ConceptType.STRATEGY))}
  - Safety Rules: {len(store.get_by_type(ConceptType.PRECAUTION))}
  - Domains: {store.list_domains()}

Workflow Demonstrated:
  ✓ Memory initialization with safety rules
  ✓ Concept storage with typed interfaces
  ✓ Multi-criteria concept retrieval
  ✓ Plan creation and verification
  ✓ Chemical compatibility checking
  ✓ Digital twin simulation
  ✓ Automatic concept distillation
""")


if __name__ == "__main__":
    main()


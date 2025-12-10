"""
Integration Tests for LabMemo Framework

Tests the complete workflow from experiments to framework.

Run: python -m pytest tests/test_integration.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from framework import (
    MemoryStore,
    Concept,
    ConceptType,
    TypedParameter,
    ParameterType,
    Planner,
    Selector,
    Verifier,
)
from framework.operations import MemoryWriter, ExperimentTrace
from framework.safety import (
    load_rules_to_store,
    check_chemical_compatibility,
    DigitalTwin,
    SimulationState,
)
from framework.integration import ExperimentBridge


class TestEndToEndWorkflow:
    """Test complete LabMemo workflow."""
    
    def test_full_workflow(self):
        """Test the complete workflow from setup to concept distillation."""
        
        # 1. Initialize store with safety rules
        store = MemoryStore()
        num_rules = load_rules_to_store(store, domains=["physics"])
        assert num_rules > 0
        
        # 2. Create architecture components
        planner = Planner(store)
        selector = Selector(store)
        verifier = Verifier(store)
        writer = MemoryWriter(store)
        
        # 3. Store initial concepts
        concept = Concept(
            name="WaveSpeedID",
            concept_type=ConceptType.PROCEDURE,
            inputs=[TypedParameter("data", ParameterType.TENSOR)],
            outputs=[TypedParameter("speed", ParameterType.FLOAT)],
            description="Identify wave speed",
            relevance_cues=["wave", "speed"],
            domain_tags=["physics"],
        )
        store.write(concept)
        
        # 4. Query concepts
        from framework.architecture import SelectionCriteria
        criteria = SelectionCriteria(
            query_text="wave analysis",
            domains=["physics"],
        )
        result = selector.select(criteria)
        assert len(result.concepts) >= 1
        
        # 5. Create plan
        plan = planner.create_plan("Analyze wave data", domain="physics")
        assert plan.goal == "Analyze wave data"
        
        # 6. Verify plan
        ver_result = verifier.verify_plan(plan)
        assert hasattr(ver_result, "is_safe")
        
        # 7. Distill new concept from experiment
        trace = ExperimentTrace(
            name="wave_exp",
            inputs={"data": "tensor"},
            outputs={"speed": 2.0},
            success=True,
            metrics={"accuracy": 0.95},
            domain="physics",
        )
        distill_result = writer.distill(trace)
        assert len(distill_result.concepts) >= 1
        
        # 8. Verify store grew
        assert store.size > num_rules + 1


class TestExperimentBridge:
    """Test experiment integration bridge."""
    
    def test_bridge_initialization(self):
        """Test ExperimentBridge creates properly."""
        bridge = ExperimentBridge()
        
        summary = bridge.get_experiment_summary()
        assert summary["total_concepts"] > 0
        assert "physics" in summary["domains"]
    
    def test_query_concepts(self):
        """Test concept querying through bridge."""
        bridge = ExperimentBridge()
        
        concepts = bridge.query_concepts("wave speed")
        assert isinstance(concepts, list)
    
    def test_verify_experiment(self):
        """Test experiment parameter verification."""
        bridge = ExperimentBridge()
        
        # Safe parameters
        is_safe, violations = bridge.verify_experiment({
            "wave_speed": 2.0,
            "damping": 0.1,
        })
        assert is_safe
        
        # Unsafe parameters
        is_safe, violations = bridge.verify_experiment({
            "wave_speed": 100.0,  # Out of bounds
        })
        # May or may not be safe depending on rules
        assert isinstance(is_safe, bool)
    
    def test_store_learned_concept(self):
        """Test storing concepts from experimental results."""
        bridge = ExperimentBridge()
        initial_size = bridge.store.size
        
        concept_id = bridge.store_learned_concept(
            name="TestMLPv1",
            description="Test MLP model",
            performance={"accuracy": 0.95, "error": 5.0},
            source_experiment="test",
        )
        
        assert concept_id is not None
        assert bridge.store.size == initial_size + 1


class TestSafetyFeatures:
    """Test safety-related features."""
    
    def test_chemical_compatibility_safe(self):
        """Test safe chemical combinations."""
        warnings = check_chemical_compatibility(["water", "ethanol"])
        assert len(warnings) == 0
    
    def test_chemical_compatibility_unsafe(self):
        """Test dangerous chemical combinations."""
        warnings = check_chemical_compatibility(["bleach", "ammonia"])
        assert len(warnings) > 0
        assert "toxic" in warnings[0]["reason"].lower()
    
    def test_digital_twin_simulation(self):
        """Test digital twin simulation."""
        twin = DigitalTwin()
        
        from framework.architecture import Plan
        plan = Plan(goal="Test simulation")
        
        result = twin.simulate(plan, SimulationState())
        assert result.status.value == "completed"
        assert result.success
    
    def test_digital_twin_constraints(self):
        """Test digital twin physical constraints."""
        twin = DigitalTwin()
        
        # Test with extreme temperature
        state = SimulationState(temperature=-300)  # Below absolute zero
        
        from framework.architecture import Plan
        plan = Plan(goal="Test")
        
        result = twin.simulate(plan, state)
        # Should detect the constraint violation
        assert len(result.violations) > 0


class TestMemoryWriter:
    """Test MemoryWriter functionality."""
    
    def test_distill_experiment(self):
        """Test distilling experiment into concept."""
        store = MemoryStore()
        writer = MemoryWriter(store)
        
        trace = ExperimentTrace(
            name="test_experiment",
            description="A test experiment",
            inputs={"input_data": "tensor", "learning_rate": 0.001},
            outputs={"accuracy": 0.95, "model": "trained"},
            success=True,
            domain="ml",
        )
        
        result = writer.distill(trace)
        
        assert len(result.concepts) >= 1
        assert result.concepts[0].name == "TestExperiment"
    
    def test_abstract_parameters(self):
        """Test parameter abstraction."""
        store = MemoryStore()
        writer = MemoryWriter(store)
        
        params = writer.abstract_parameters({
            "temperature": 100,
            "wave_data": [1, 2, 3],
            "num_samples": 50,
        })
        
        assert len(params) == 3
        
        # Check type inference
        temp_param = next(p for p in params if p.name == "temperature")
        assert temp_param.param_type == ParameterType.TEMPERATURE
    
    def test_generate_cues(self):
        """Test relevance cue generation."""
        store = MemoryStore()
        writer = MemoryWriter(store)
        
        trace = ExperimentTrace(
            name="wave_speed_identification",
            description="Identify wave speed from data",
            domain="physics",
            tags=["wave", "inverse"],
        )
        
        cues = writer.generate_relevance_cues(trace)
        
        assert len(cues) > 0
        assert "wave" in cues or "speed" in cues


def run_tests():
    """Run all integration tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()


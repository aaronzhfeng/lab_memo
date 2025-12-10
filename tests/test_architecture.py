"""
Tests for LabMemo Architecture Module

Run: python -m pytest tests/test_architecture.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from framework.core import (
    Concept,
    ConceptType,
    TypedParameter,
    ParameterType,
    SafetyRule,
    Severity,
    MemoryStore,
)
from framework.architecture import (
    Plan,
    PlanStep,
    Planner,
    SelectionCriteria,
    Selector,
    VerificationLevel,
    Verifier,
)


@pytest.fixture
def populated_store():
    """Create a memory store with test concepts."""
    store = MemoryStore()
    
    store.write(Concept(
        name="DataPreprocess",
        concept_type=ConceptType.PROCEDURE,
        inputs=[TypedParameter("raw_data", ParameterType.TENSOR)],
        outputs=[TypedParameter("clean_data", ParameterType.TENSOR)],
        description="Preprocess raw data",
        relevance_cues=["preprocess", "clean", "data"],
        domain_tags=["data"],
    ))
    
    store.write(Concept(
        name="ModelTraining",
        concept_type=ConceptType.PROCEDURE,
        inputs=[TypedParameter("data", ParameterType.TENSOR)],
        outputs=[TypedParameter("model", ParameterType.ANY)],
        description="Train a model on data",
        relevance_cues=["train", "model", "learning"],
        domain_tags=["ml"],
    ))
    
    store.write(Concept(
        name="Evaluation",
        concept_type=ConceptType.PROCEDURE,
        inputs=[TypedParameter("model", ParameterType.ANY)],
        outputs=[TypedParameter("metrics", ParameterType.DICT)],
        description="Evaluate model performance",
        relevance_cues=["evaluate", "test", "metrics"],
        domain_tags=["ml"],
    ))
    
    store.write(SafetyRule(
        name="DataSizeLimit",
        inputs=[TypedParameter("data_size", ParameterType.INTEGER)],
        constraint="data_size < 1000000",
        severity=Severity.WARNING,
        relevance_cues=["data", "size", "limit"],
        domain_tags=["safety"],
    ))
    
    return store


class TestPlan:
    """Tests for Plan and PlanStep."""
    
    def test_create_plan(self):
        plan = Plan(goal="Test goal")
        assert plan.goal == "Test goal"
        assert len(plan.steps) == 0
        assert plan.status == "draft"
    
    def test_add_step(self):
        plan = Plan(goal="Test")
        concept = Concept("Test", ConceptType.PROCEDURE)
        
        step = plan.add_step(concept, inputs={"x": 1}, outputs={"y": "result"})
        
        assert len(plan.steps) == 1
        assert step.concept_name == "Test"
        assert step.inputs == {"x": 1}
    
    def test_get_ready_steps(self):
        plan = Plan(goal="Test")
        c1 = Concept("Step1", ConceptType.PROCEDURE)
        c2 = Concept("Step2", ConceptType.PROCEDURE)
        
        step1 = plan.add_step(c1, {}, {})
        step2 = plan.add_step(c2, {}, {}, depends_on=[step1.id])
        
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].id == step1.id
        
        # Mark step1 complete
        step1.status = "completed"
        ready = plan.get_ready_steps()
        assert len(ready) == 1
        assert ready[0].id == step2.id
    
    def test_is_complete(self):
        plan = Plan(goal="Test")
        concept = Concept("Test", ConceptType.PROCEDURE)
        step = plan.add_step(concept, {}, {})
        
        assert not plan.is_complete()
        
        step.status = "completed"
        assert plan.is_complete()


class TestPlanner:
    """Tests for Planner."""
    
    def test_create_planner(self, populated_store):
        planner = Planner(populated_store)
        assert planner.memory == populated_store
    
    def test_create_plan(self, populated_store):
        planner = Planner(populated_store)
        plan = planner.create_plan("Train a model on data")
        
        assert plan.goal == "Train a model on data"
        assert isinstance(plan, Plan)
    
    def test_validate_plan(self, populated_store):
        planner = Planner(populated_store)
        
        # Create a valid plan
        plan = Plan(goal="Test")
        concept = populated_store.get_by_name("DataPreprocess")
        plan.add_step(concept, inputs={}, outputs={})
        
        result = planner.validate_plan(plan)
        # Should pass basic validation (concept exists)
        assert isinstance(result.is_valid, bool)


class TestSelector:
    """Tests for Selector."""
    
    def test_create_selector(self, populated_store):
        selector = Selector(populated_store)
        assert selector.memory == populated_store
    
    def test_select_by_text(self, populated_store):
        selector = Selector(populated_store)
        
        criteria = SelectionCriteria(
            query_text="train model",
            top_k=3,
        )
        result = selector.select(criteria)
        
        assert len(result.concepts) <= 3
        assert result.total_candidates >= 0
    
    def test_select_by_domain(self, populated_store):
        selector = Selector(populated_store)
        
        criteria = SelectionCriteria(
            domains=["ml"],
            top_k=5,
        )
        result = selector.select(criteria)
        
        for concept in result.concepts:
            assert "ml" in [d.lower() for d in concept.domain_tags]
    
    def test_select_by_type(self, populated_store):
        selector = Selector(populated_store)
        
        criteria = SelectionCriteria(
            concept_types=[ConceptType.PROCEDURE],
            top_k=10,
        )
        result = selector.select(criteria)
        
        for concept in result.concepts:
            assert concept.concept_type == ConceptType.PROCEDURE
    
    def test_select_for_task(self, populated_store):
        selector = Selector(populated_store)
        
        result = selector.select_for_task(
            task_description="preprocess and clean data",
            available_inputs={"raw_data": "tensor"},
            required_outputs=["clean_data"],
        )
        
        assert isinstance(result.concepts, list)


class TestVerifier:
    """Tests for Verifier."""
    
    def test_create_verifier(self, populated_store):
        verifier = Verifier(populated_store)
        assert verifier.memory == populated_store
    
    def test_verify_safe_action(self, populated_store):
        verifier = Verifier(populated_store)
        
        result = verifier.verify_action("test", {"data_size": 100})
        assert result.is_safe
    
    def test_verify_unsafe_action(self, populated_store):
        verifier = Verifier(populated_store)
        
        result = verifier.verify_action("test", {"data_size": 10000000})
        # Should catch the data size limit
        assert len(result.violations) > 0 or len(result.warnings) > 0
    
    def test_verification_levels(self, populated_store):
        # Minimal level
        verifier_min = Verifier(populated_store, level=VerificationLevel.MINIMAL)
        assert verifier_min.level == VerificationLevel.MINIMAL
        
        # Strict level
        verifier_strict = Verifier(populated_store, level=VerificationLevel.STRICT)
        assert verifier_strict.level == VerificationLevel.STRICT
    
    def test_verify_plan(self, populated_store):
        verifier = Verifier(populated_store)
        plan = Plan(goal="Test plan")
        
        result = verifier.verify_plan(plan)
        assert hasattr(result, "is_safe")
        assert hasattr(result, "violations")


def run_tests():
    """Run all tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()


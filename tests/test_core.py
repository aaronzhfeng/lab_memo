"""
Tests for LabMemo Core Module

Run: python -m pytest tests/test_core.py -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from framework.core import (
    ConceptType,
    ParameterType,
    TypedParameter,
    Constraint,
    Concept,
    SafetyRule,
    Severity,
    MemoryStore,
    Query,
)


class TestTypedParameter:
    """Tests for TypedParameter."""
    
    def test_create_parameter(self):
        param = TypedParameter(
            name="temperature",
            param_type=ParameterType.TEMPERATURE,
            description="Target temperature",
            unit="°C",
        )
        assert param.name == "temperature"
        assert param.param_type == ParameterType.TEMPERATURE
        assert param.unit == "°C"
    
    def test_validate_required(self):
        param = TypedParameter("value", ParameterType.FLOAT, required=True)
        is_valid, error = param.validate(None)
        assert not is_valid
        assert "required" in error.lower()
    
    def test_validate_with_constraint(self):
        param = TypedParameter(
            "temp",
            ParameterType.TEMPERATURE,
            constraints=[Constraint("max", 100)],
        )
        is_valid, _ = param.validate(50)
        assert is_valid
        
        is_valid, error = param.validate(150)
        assert not is_valid
    
    def test_serialization(self):
        param = TypedParameter("x", ParameterType.FLOAT, description="test")
        data = param.to_dict()
        restored = TypedParameter.from_dict(data)
        assert restored.name == param.name
        assert restored.description == param.description


class TestConcept:
    """Tests for Concept."""
    
    def test_create_concept(self):
        concept = Concept(
            name="TestProcedure",
            concept_type=ConceptType.PROCEDURE,
            description="A test procedure",
        )
        assert concept.name == "TestProcedure"
        assert concept.concept_type == ConceptType.PROCEDURE
        assert concept.confidence == 1.0
    
    def test_concept_with_io(self):
        concept = Concept(
            name="Transform",
            concept_type=ConceptType.PROCEDURE,
            inputs=[TypedParameter("input", ParameterType.TENSOR)],
            outputs=[TypedParameter("output", ParameterType.TENSOR)],
        )
        assert len(concept.inputs) == 1
        assert len(concept.outputs) == 1
    
    def test_validate_inputs(self):
        concept = Concept(
            name="Test",
            concept_type=ConceptType.PROCEDURE,
            inputs=[
                TypedParameter("x", ParameterType.FLOAT, required=True),
                TypedParameter("y", ParameterType.FLOAT, required=False),
            ],
        )
        
        # Valid inputs
        result = concept.validate_inputs({"x": 1.0})
        assert result.is_valid
        
        # Missing required
        result = concept.validate_inputs({"y": 2.0})
        assert not result.is_valid
    
    def test_success_rate(self):
        concept = Concept(
            name="Test",
            concept_type=ConceptType.PROCEDURE,
            success_count=9,
            failure_count=1,
        )
        assert concept.success_rate == 0.9
    
    def test_serialization(self):
        concept = Concept(
            name="Test",
            concept_type=ConceptType.PROCEDURE,
            description="Test concept",
            relevance_cues=["test", "demo"],
        )
        
        data = concept.to_dict()
        restored = Concept.from_dict(data)
        
        assert restored.name == concept.name
        assert restored.concept_type == concept.concept_type
        assert restored.relevance_cues == concept.relevance_cues


class TestSafetyRule:
    """Tests for SafetyRule."""
    
    def test_create_rule(self):
        rule = SafetyRule(
            name="TempLimit",
            inputs=[TypedParameter("temp", ParameterType.TEMPERATURE)],
            condition="heating",
            constraint="temp < 100",
            severity=Severity.WARNING,
        )
        assert rule.concept_type == ConceptType.PRECAUTION
        assert rule.severity == Severity.WARNING
    
    def test_check_rule_pass(self):
        rule = SafetyRule(
            name="TempLimit",
            inputs=[TypedParameter("temp", ParameterType.TEMPERATURE)],
            constraint="temp < 100",
            severity=Severity.WARNING,
        )
        
        result = rule.check({"temp": 50})
        assert result is None  # No violation
    
    def test_check_rule_fail(self):
        rule = SafetyRule(
            name="TempLimit",
            inputs=[TypedParameter("temp", ParameterType.TEMPERATURE)],
            constraint="temp < 100",
            severity=Severity.CRITICAL,
        )
        
        result = rule.check({"temp": 150})
        assert result is not None
        assert "violation" in result.lower()


class TestMemoryStore:
    """Tests for MemoryStore."""
    
    def test_create_store(self):
        store = MemoryStore()
        assert store.size == 0
    
    def test_write_concept(self):
        store = MemoryStore()
        concept = Concept(
            name="Test",
            concept_type=ConceptType.PROCEDURE,
            domain_tags=["test"],
        )
        
        cid = store.write(concept)
        assert cid == concept.id
        assert store.size == 1
    
    def test_read_by_type(self):
        store = MemoryStore()
        
        store.write(Concept("P1", ConceptType.PROCEDURE))
        store.write(Concept("P2", ConceptType.PROCEDURE))
        store.write(Concept("S1", ConceptType.STRATEGY))
        
        procedures = store.get_by_type(ConceptType.PROCEDURE)
        assert len(procedures) == 2
        
        strategies = store.get_by_type(ConceptType.STRATEGY)
        assert len(strategies) == 1
    
    def test_read_by_domain(self):
        store = MemoryStore()
        
        store.write(Concept("C1", ConceptType.PROCEDURE, domain_tags=["physics"]))
        store.write(Concept("C2", ConceptType.PROCEDURE, domain_tags=["chemistry"]))
        store.write(Concept("C3", ConceptType.PROCEDURE, domain_tags=["physics"]))
        
        physics = store.get_by_domain("physics")
        assert len(physics) == 2
    
    def test_query(self):
        store = MemoryStore()
        
        store.write(Concept(
            name="WaveAnalysis",
            concept_type=ConceptType.PROCEDURE,
            relevance_cues=["wave", "analysis"],
            domain_tags=["physics"],
        ))
        
        query = Query(
            relevance_cues=["wave"],
            domains=["physics"],
        )
        results = store.read(query)
        
        assert len(results.concepts) >= 1
    
    def test_get_by_name(self):
        store = MemoryStore()
        
        store.write(Concept("UniqueTest", ConceptType.PROCEDURE))
        
        found = store.get_by_name("UniqueTest")
        assert found is not None
        assert found.name == "UniqueTest"
        
        not_found = store.get_by_name("NonExistent")
        assert not_found is None


def run_tests():
    """Run all tests."""
    pytest.main([__file__, "-v"])


if __name__ == "__main__":
    run_tests()


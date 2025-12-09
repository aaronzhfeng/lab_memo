"""
LabMemo Concept Schema

Defines the PS-style (Program Synthesis) concept abstraction for storing
reusable, modular knowledge in the LabMemo memory system.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid
import json

from .types import (
    ConceptType, 
    TypedParameter, 
    ValidationResult,
    Severity,
)


@dataclass
class Concept:
    """
    A LabMemo concept entry using PS-style abstraction.
    
    Concepts are the fundamental unit of knowledge in LabMemo. They represent
    reusable, parameterized procedures, rules, strategies, or precautions
    that can be composed to solve new problems.
    
    Example:
        concept = Concept(
            name="GradualHeating",
            concept_type=ConceptType.PROCEDURE,
            inputs=[
                TypedParameter("vessel", ParameterType.CONTAINER),
                TypedParameter("target_temp", ParameterType.TEMPERATURE),
            ],
            outputs=[
                TypedParameter("heated_substance", ParameterType.SUBSTANCE),
            ],
            description="Gradually heat a substance to target temperature",
            relevance_cues=["heating", "temperature control", "avoid overshoot"],
        )
    """
    
    # Identity
    name: str
    concept_type: ConceptType
    
    # Interface (typed parameters) - PS-style
    inputs: List[TypedParameter] = field(default_factory=list)
    outputs: List[TypedParameter] = field(default_factory=list)
    
    # Content
    description: str = ""
    implementation: Optional[str] = None  # Pseudocode or executable code
    
    # Retrieval cues
    relevance_cues: List[str] = field(default_factory=list)
    domain_tags: List[str] = field(default_factory=list)
    
    # Metadata
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    confidence: float = 1.0  # 0.0 to 1.0
    source_experiment: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    times_used: int = 0
    success_count: int = 0
    failure_count: int = 0
    
    # Relationships
    parent_concepts: List[str] = field(default_factory=list)  # IDs of parent concepts
    child_concepts: List[str] = field(default_factory=list)   # IDs of derived concepts
    related_concepts: List[str] = field(default_factory=list) # IDs of related concepts
    
    @property
    def success_rate(self) -> float:
        """Calculate success rate from usage history."""
        total = self.success_count + self.failure_count
        if total == 0:
            return 1.0  # Assume success if never used
        return self.success_count / total
    
    def validate_inputs(self, values: Dict[str, Any]) -> ValidationResult:
        """
        Validate input values against the concept's input schema.
        
        Args:
            values: Dictionary mapping parameter names to values
            
        Returns:
            ValidationResult with any errors or warnings
        """
        result = ValidationResult(is_valid=True)
        
        for param in self.inputs:
            value = values.get(param.name)
            is_valid, error = param.validate(value)
            if not is_valid:
                result.add_error(error)
        
        # Check for unexpected parameters
        expected_names = {p.name for p in self.inputs}
        for name in values:
            if name not in expected_names:
                result.add_warning(f"Unexpected parameter: '{name}'")
        
        return result
    
    def validate_outputs(self, values: Dict[str, Any]) -> ValidationResult:
        """Validate output values against the concept's output schema."""
        result = ValidationResult(is_valid=True)
        
        for param in self.outputs:
            value = values.get(param.name)
            is_valid, error = param.validate(value)
            if not is_valid:
                result.add_error(error)
        
        return result
    
    def record_usage(self, success: bool):
        """Record a usage of this concept."""
        self.times_used += 1
        if success:
            self.success_count += 1
        else:
            self.failure_count += 1
        self.updated_at = datetime.now()
    
    def matches_cues(self, query_cues: List[str], threshold: float = 0.3) -> bool:
        """
        Check if this concept matches the given relevance cues.
        
        Args:
            query_cues: List of cue strings to match against
            threshold: Minimum fraction of cues that must match
            
        Returns:
            True if enough cues match
        """
        if not query_cues or not self.relevance_cues:
            return False
        
        query_set = set(c.lower() for c in query_cues)
        concept_set = set(c.lower() for c in self.relevance_cues)
        
        # Check for any overlap
        matches = len(query_set & concept_set)
        
        # Also check for partial matches (substring)
        for q in query_set:
            for c in concept_set:
                if q in c or c in q:
                    matches += 0.5
        
        return matches / len(query_set) >= threshold
    
    def matches_domain(self, domains: List[str]) -> bool:
        """Check if this concept belongs to any of the given domains."""
        if not domains:
            return True
        return any(d.lower() in [t.lower() for t in self.domain_tags] for d in domains)
    
    def to_dict(self) -> Dict:
        """Serialize concept to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "concept_type": self.concept_type.value,
            "inputs": [p.to_dict() for p in self.inputs],
            "outputs": [p.to_dict() for p in self.outputs],
            "description": self.description,
            "implementation": self.implementation,
            "relevance_cues": self.relevance_cues,
            "domain_tags": self.domain_tags,
            "confidence": self.confidence,
            "source_experiment": self.source_experiment,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "times_used": self.times_used,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "parent_concepts": self.parent_concepts,
            "child_concepts": self.child_concepts,
            "related_concepts": self.related_concepts,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "Concept":
        """Deserialize concept from dictionary."""
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            name=data["name"],
            concept_type=ConceptType(data["concept_type"]),
            inputs=[TypedParameter.from_dict(p) for p in data.get("inputs", [])],
            outputs=[TypedParameter.from_dict(p) for p in data.get("outputs", [])],
            description=data.get("description", ""),
            implementation=data.get("implementation"),
            relevance_cues=data.get("relevance_cues", []),
            domain_tags=data.get("domain_tags", []),
            confidence=data.get("confidence", 1.0),
            source_experiment=data.get("source_experiment"),
            created_at=datetime.fromisoformat(data["created_at"]) if "created_at" in data else datetime.now(),
            updated_at=datetime.fromisoformat(data["updated_at"]) if "updated_at" in data else datetime.now(),
            times_used=data.get("times_used", 0),
            success_count=data.get("success_count", 0),
            failure_count=data.get("failure_count", 0),
            parent_concepts=data.get("parent_concepts", []),
            child_concepts=data.get("child_concepts", []),
            related_concepts=data.get("related_concepts", []),
        )
    
    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2)
    
    @classmethod
    def from_json(cls, json_str: str) -> "Concept":
        """Deserialize from JSON string."""
        return cls.from_dict(json.loads(json_str))
    
    def __repr__(self) -> str:
        return f"Concept(name='{self.name}', type={self.concept_type.value}, inputs={len(self.inputs)}, outputs={len(self.outputs)})"
    
    def __str__(self) -> str:
        inputs_str = ", ".join(f"{p.name}: {p.param_type}" for p in self.inputs)
        outputs_str = ", ".join(f"{p.name}: {p.param_type}" for p in self.outputs)
        return f"{self.concept_type.value.upper()} {self.name}({inputs_str}) -> ({outputs_str})"


@dataclass
class SafetyRule:
    """
    A safety rule for the Verifier component.
    
    Safety rules are checked before plan execution to prevent dangerous operations.
    
    Example:
        rule = SafetyRule(
            name="AvoidOverheating",
            condition="heating flammable substances",
            constraint="target_temp < flash_point - 20",
            severity=Severity.CRITICAL,
            inputs=[
                TypedParameter("substance", ParameterType.SUBSTANCE),
                TypedParameter("flash_point", ParameterType.TEMPERATURE),
                TypedParameter("target_temp", ParameterType.TEMPERATURE),
            ],
        )
    """
    
    # Identity
    name: str
    
    # Typed interface
    inputs: List[TypedParameter] = field(default_factory=list)
    
    # Rule specification
    condition: str = ""           # When this rule applies
    constraint: str = ""          # What must be true (expression)
    severity: Severity = Severity.WARNING
    violation_action: str = "halt"  # "halt", "warn", "log"
    
    # Metadata
    description: str = ""
    relevance_cues: List[str] = field(default_factory=list)
    domain_tags: List[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    confidence: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    @property
    def concept_type(self) -> ConceptType:
        """Safety rules are always PRECAUTION type."""
        return ConceptType.PRECAUTION
    
    @property
    def success_rate(self) -> float:
        """Safety rules always have 100% success rate."""
        return 1.0
    
    @property
    def times_used(self) -> int:
        """Track usage (always 0 for safety rules)."""
        return 0
    
    @property
    def outputs(self) -> List[TypedParameter]:
        """Safety rules have no outputs."""
        return []
    
    @property
    def success_count(self) -> int:
        """Safety rules don't track success count."""
        return 0
    
    @property
    def failure_count(self) -> int:
        """Safety rules don't track failure count."""
        return 0
    
    def check(self, context: Dict[str, Any]) -> Optional[str]:
        """
        Check if this safety rule is violated in the given context.
        
        Args:
            context: Dictionary of current parameter values
            
        Returns:
            Error message if violated, None if safe
        """
        # Simple constraint evaluation
        # In production, use a proper expression evaluator
        try:
            # Create a safe evaluation context
            safe_context = {k: v for k, v in context.items() if not k.startswith("_")}
            
            # Evaluate the constraint
            result = eval(self.constraint, {"__builtins__": {}}, safe_context)
            
            if not result:
                return f"Safety violation ({self.severity.value}): {self.name} - {self.constraint}"
            
        except Exception as e:
            # If we can't evaluate, assume it might be violated
            return f"Could not verify safety rule '{self.name}': {e}"
        
        return None
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "id": self.id,
            "name": self.name,
            "concept_type": self.concept_type.value,
            "inputs": [p.to_dict() for p in self.inputs],
            "description": self.description,
            "relevance_cues": self.relevance_cues,
            "domain_tags": self.domain_tags,
            "confidence": self.confidence,
            "condition": self.condition,
            "constraint": self.constraint,
            "severity": self.severity.value,
            "violation_action": self.violation_action,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "SafetyRule":
        """Deserialize from dictionary."""
        return cls(
            id=data.get("id", str(uuid.uuid4())),
            name=data["name"],
            inputs=[TypedParameter.from_dict(p) for p in data.get("inputs", [])],
            description=data.get("description", ""),
            relevance_cues=data.get("relevance_cues", []),
            domain_tags=data.get("domain_tags", []),
            confidence=data.get("confidence", 1.0),
            condition=data.get("condition", ""),
            constraint=data.get("constraint", ""),
            severity=Severity(data.get("severity", "warning")),
            violation_action=data.get("violation_action", "halt"),
        )
    
    def __repr__(self) -> str:
        return f"SafetyRule(name='{self.name}', severity={self.severity.value})"


# Pre-defined example concepts for demonstration
EXAMPLE_CONCEPTS = {
    "gradual_heating": Concept(
        name="GradualHeating",
        concept_type=ConceptType.PROCEDURE,
        inputs=[
            TypedParameter("vessel", "container", description="Container holding the substance"),
            TypedParameter("substance", "substance", description="Substance to heat"),
            TypedParameter("target_temp", "temperature", description="Target temperature in °C"),
            TypedParameter("heating_rate", "numeric", description="Rate of heating in °C/min", required=False),
        ],
        outputs=[
            TypedParameter("heated_substance", "substance", description="The heated substance"),
            TypedParameter("final_temp", "temperature", description="Actual final temperature"),
        ],
        description="Gradually heat a substance to a target temperature with controlled rate",
        relevance_cues=["heating", "temperature control", "gradual", "avoid overshoot"],
        domain_tags=["chemistry", "thermal"],
    ),
    
    "avoid_overheating": SafetyRule(
        name="AvoidOverheating",
        inputs=[
            TypedParameter("substance", "substance"),
            TypedParameter("flash_point", "temperature"),
            TypedParameter("target_temp", "temperature"),
        ],
        description="Do not heat flammable substances to within 20°C of their flash point",
        relevance_cues=["flammable", "heating", "flash point", "safety"],
        domain_tags=["chemistry", "safety"],
        condition="heating flammable substances",
        constraint="target_temp < flash_point - 20",
        severity=Severity.CRITICAL,
    ),
}


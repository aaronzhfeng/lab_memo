"""
LabMemo Memory Writer

Automatically distills experimental traces into reusable concepts.
This is the key component for building the concept-level memory from experience.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
import re
import logging

from ..core import (
    Concept,
    ConceptType,
    TypedParameter,
    ParameterType,
    MemoryStore,
    ValidationResult,
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentTrace:
    """Record of an experiment execution."""
    
    name: str
    description: str = ""
    
    # Inputs and outputs
    inputs: Dict[str, Any] = field(default_factory=dict)
    outputs: Dict[str, Any] = field(default_factory=dict)
    
    # Execution details
    steps: List[str] = field(default_factory=list)
    duration_seconds: float = 0.0
    
    # Outcome
    success: bool = True
    error_message: Optional[str] = None
    
    # Metadata
    domain: str = "general"
    tags: List[str] = field(default_factory=list)
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Performance metrics
    metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class DistillationResult:
    """Result of concept distillation from experiment."""
    
    concepts: List[Concept]
    warnings: List[str] = field(default_factory=list)
    source_trace: Optional[str] = None


class MemoryWriter:
    """
    Distills experimental outcomes into reusable concepts.
    
    The MemoryWriter is responsible for:
    - Converting experiment traces into concepts
    - Abstracting specific values into typed parameters
    - Generating relevance cues for retrieval
    - Validating and storing concepts
    
    Example:
        writer = MemoryWriter(store)
        
        trace = ExperimentTrace(
            name="wave_speed_identification",
            inputs={"wave_data": tensor, "num_samples": 50},
            outputs={"wave_speed": 2.0, "error": 0.04},
            success=True,
            metrics={"accuracy": 0.96, "time": 1.5},
        )
        
        result = writer.distill(trace)
        for concept in result.concepts:
            print(f"Created: {concept.name}")
    """
    
    def __init__(self, memory: MemoryStore):
        """
        Initialize the MemoryWriter.
        
        Args:
            memory: MemoryStore to write concepts to
        """
        self.memory = memory
        
        # Type inference rules
        self._type_patterns = {
            ParameterType.TEMPERATURE: ["temp", "temperature", "heat"],
            ParameterType.PRESSURE: ["pressure", "psi", "atm", "bar"],
            ParameterType.VOLUME: ["volume", "vol", "ml", "liter"],
            ParameterType.MASS: ["mass", "weight", "gram", "kg"],
            ParameterType.TIME_DURATION: ["time", "duration", "seconds", "minutes"],
            ParameterType.FLOAT: ["rate", "speed", "velocity", "error", "accuracy"],
            ParameterType.INTEGER: ["count", "num", "samples", "points", "steps"],
            ParameterType.TENSOR: ["tensor", "array", "data", "matrix", "snapshot"],
            ParameterType.STRING: ["name", "label", "id", "type"],
            ParameterType.BOOLEAN: ["is_", "has_", "enable", "flag"],
        }
    
    def distill(
        self,
        trace: ExperimentTrace,
        auto_store: bool = True,
    ) -> DistillationResult:
        """
        Distill an experiment trace into reusable concepts.
        
        Pipeline:
        1. Extract procedure concept from trace
        2. Abstract specific values into typed parameters
        3. Generate relevance cues
        4. Validate and optionally store
        
        Args:
            trace: The experiment trace to distill
            auto_store: Whether to automatically store the concepts
            
        Returns:
            DistillationResult with extracted concepts
        """
        concepts = []
        warnings = []
        
        # 1. Create main procedure concept
        procedure = self._create_procedure_concept(trace)
        concepts.append(procedure)
        
        # 2. Extract any rules or precautions from the trace
        if trace.error_message:
            precaution = self._create_precaution_from_error(trace)
            if precaution:
                concepts.append(precaution)
        
        # 3. Extract strategy if multi-step
        if len(trace.steps) > 2:
            strategy = self._create_strategy_concept(trace)
            if strategy:
                concepts.append(strategy)
        
        # 4. Validate and store
        for concept in concepts:
            validation = self.memory.validate(concept)
            if not validation.is_valid:
                warnings.extend(validation.errors)
            elif auto_store:
                try:
                    self.memory.write(concept)
                    logger.info(f"Stored concept: {concept.name}")
                except Exception as e:
                    warnings.append(f"Failed to store {concept.name}: {e}")
        
        return DistillationResult(
            concepts=concepts,
            warnings=warnings,
            source_trace=trace.name,
        )
    
    def _create_procedure_concept(self, trace: ExperimentTrace) -> Concept:
        """Create a procedure concept from the trace."""
        
        # Abstract inputs
        inputs = self.abstract_parameters(trace.inputs)
        
        # Abstract outputs
        outputs = self.abstract_parameters(trace.outputs)
        
        # Generate relevance cues
        cues = self.generate_relevance_cues(trace)
        
        # Calculate confidence from metrics
        confidence = self._calculate_confidence(trace)
        
        # Create description
        description = trace.description or self._generate_description(trace)
        
        # Generate implementation from steps
        implementation = None
        if trace.steps:
            implementation = "\n".join(f"{i+1}. {step}" for i, step in enumerate(trace.steps))
        
        return Concept(
            name=self._normalize_name(trace.name),
            concept_type=ConceptType.PROCEDURE,
            inputs=inputs,
            outputs=outputs,
            description=description,
            implementation=implementation,
            relevance_cues=cues,
            domain_tags=[trace.domain] + trace.tags,
            confidence=confidence,
            source_experiment=trace.name,
        )
    
    def _create_precaution_from_error(self, trace: ExperimentTrace):
        """Create a precaution concept from an error."""
        from ..core import SafetyRule, Severity
        
        if not trace.error_message:
            return None
        
        # Simple error analysis
        error_lower = trace.error_message.lower()
        
        severity = Severity.WARNING
        if any(word in error_lower for word in ["critical", "fatal", "danger"]):
            severity = Severity.CRITICAL
        elif any(word in error_lower for word in ["error", "failed"]):
            severity = Severity.ERROR
        
        return SafetyRule(
            name=f"Avoid_{self._normalize_name(trace.name)}_Error",
            inputs=self.abstract_parameters(trace.inputs),
            description=f"Precaution learned from failed experiment: {trace.error_message}",
            condition=f"executing {trace.name}",
            constraint="True",  # Placeholder - would need more context
            severity=severity,
            relevance_cues=self.generate_relevance_cues(trace) + ["error", "precaution"],
            domain_tags=[trace.domain, "safety"] + trace.tags,
        )
    
    def _create_strategy_concept(self, trace: ExperimentTrace) -> Optional[Concept]:
        """Create a strategy concept from multi-step trace."""
        if len(trace.steps) < 3:
            return None
        
        return Concept(
            name=f"{self._normalize_name(trace.name)}_Strategy",
            concept_type=ConceptType.STRATEGY,
            inputs=self.abstract_parameters(trace.inputs),
            outputs=self.abstract_parameters(trace.outputs),
            description=f"Strategy for {trace.description or trace.name}",
            implementation="\n".join(trace.steps),
            relevance_cues=self.generate_relevance_cues(trace) + ["strategy", "approach"],
            domain_tags=[trace.domain] + trace.tags,
            confidence=self._calculate_confidence(trace),
            source_experiment=trace.name,
        )
    
    def abstract_parameters(
        self,
        specific_values: Dict[str, Any],
    ) -> List[TypedParameter]:
        """
        Convert specific values into typed parameters.
        
        Examples:
            {"temperature": 50} → TypedParameter("temperature", TEMPERATURE)
            {"wave_data": tensor} → TypedParameter("wave_data", TENSOR)
        
        Args:
            specific_values: Dictionary of parameter names to values
            
        Returns:
            List of TypedParameter objects
        """
        parameters = []
        
        for name, value in specific_values.items():
            param_type = self._infer_type(name, value)
            
            # Infer description from name
            description = self._name_to_description(name)
            
            # Infer unit if applicable
            unit = self._infer_unit(name, param_type)
            
            parameters.append(TypedParameter(
                name=name,
                param_type=param_type,
                description=description,
                unit=unit,
            ))
        
        return parameters
    
    def _infer_type(self, name: str, value: Any) -> ParameterType:
        """Infer parameter type from name and value."""
        name_lower = name.lower()
        
        # Check name patterns first
        for param_type, patterns in self._type_patterns.items():
            if any(pattern in name_lower for pattern in patterns):
                return param_type
        
        # Fall back to value type
        if isinstance(value, bool):
            return ParameterType.BOOLEAN
        elif isinstance(value, int):
            return ParameterType.INTEGER
        elif isinstance(value, float):
            return ParameterType.FLOAT
        elif isinstance(value, str):
            return ParameterType.STRING
        elif isinstance(value, (list, tuple)):
            return ParameterType.LIST
        elif isinstance(value, dict):
            return ParameterType.DICT
        else:
            # Check for tensor-like objects
            if hasattr(value, 'shape') or hasattr(value, 'ndim'):
                return ParameterType.TENSOR
            return ParameterType.ANY
    
    def _infer_unit(self, name: str, param_type: ParameterType) -> Optional[str]:
        """Infer unit from parameter name and type."""
        name_lower = name.lower()
        
        units = {
            ParameterType.TEMPERATURE: "°C",
            ParameterType.PRESSURE: "atm",
            ParameterType.VOLUME: "mL",
            ParameterType.MASS: "g",
            ParameterType.TIME_DURATION: "s",
        }
        
        if param_type in units:
            return units[param_type]
        
        # Check for explicit units in name
        if "seconds" in name_lower or "_s" in name_lower:
            return "s"
        elif "minutes" in name_lower:
            return "min"
        elif "percent" in name_lower or "pct" in name_lower:
            return "%"
        
        return None
    
    def _name_to_description(self, name: str) -> str:
        """Convert parameter name to human-readable description."""
        # Split on underscores and camelCase
        words = re.sub(r'([A-Z])', r' \1', name).replace('_', ' ').split()
        return ' '.join(word.capitalize() for word in words)
    
    def generate_relevance_cues(self, trace: ExperimentTrace) -> List[str]:
        """
        Generate relevance cues for retrieval.
        
        Extracts semantic hooks from:
        - Experiment name
        - Description
        - Input/output names
        - Domain tags
        
        Args:
            trace: The experiment trace
            
        Returns:
            List of relevance cue strings
        """
        cues = set()
        
        # From name
        name_words = re.sub(r'([A-Z])', r' \1', trace.name).replace('_', ' ').split()
        cues.update(w.lower() for w in name_words if len(w) > 2)
        
        # From description
        if trace.description:
            desc_words = trace.description.split()
            stopwords = {'the', 'a', 'an', 'to', 'from', 'for', 'with', 'and', 'or', 'in', 'on', 'is', 'be', 'of'}
            cues.update(w.lower().strip('.,!?') for w in desc_words 
                       if w.lower() not in stopwords and len(w) > 2)
        
        # From input/output names
        for name in list(trace.inputs.keys()) + list(trace.outputs.keys()):
            words = re.sub(r'([A-Z])', r' \1', name).replace('_', ' ').split()
            cues.update(w.lower() for w in words if len(w) > 2)
        
        # From domain
        cues.add(trace.domain.lower())
        cues.update(t.lower() for t in trace.tags)
        
        return list(cues)[:15]  # Limit cues
    
    def _calculate_confidence(self, trace: ExperimentTrace) -> float:
        """Calculate confidence score from trace metrics."""
        if not trace.success:
            return 0.3  # Low confidence for failed experiments
        
        confidence = 0.8  # Base confidence for successful experiment
        
        # Boost from accuracy metric
        if "accuracy" in trace.metrics:
            confidence = min(1.0, trace.metrics["accuracy"])
        elif "error" in trace.metrics:
            # Convert error percentage to confidence
            error = trace.metrics["error"]
            confidence = max(0.5, 1.0 - error / 100)
        
        return round(confidence, 2)
    
    def _generate_description(self, trace: ExperimentTrace) -> str:
        """Generate description from trace if not provided."""
        parts = [f"Procedure for {trace.name.replace('_', ' ')}"]
        
        if trace.inputs:
            input_names = list(trace.inputs.keys())[:3]
            parts.append(f"using {', '.join(input_names)}")
        
        if trace.outputs:
            output_names = list(trace.outputs.keys())[:3]
            parts.append(f"to produce {', '.join(output_names)}")
        
        return " ".join(parts)
    
    def _normalize_name(self, name: str) -> str:
        """Normalize experiment name to concept name format."""
        # Convert to PascalCase
        words = re.sub(r'[_\-\s]+', ' ', name).split()
        return ''.join(word.capitalize() for word in words)
    
    def batch_distill(
        self,
        traces: List[ExperimentTrace],
        auto_store: bool = True,
    ) -> List[DistillationResult]:
        """
        Distill multiple experiment traces.
        
        Args:
            traces: List of experiment traces
            auto_store: Whether to auto-store concepts
            
        Returns:
            List of DistillationResults
        """
        results = []
        for trace in traces:
            result = self.distill(trace, auto_store=auto_store)
            results.append(result)
        return results


"""
LabMemo Type System

Defines the type system for concept parameters and interfaces.
Based on the PS-style (Program Synthesis) abstraction described in the paper.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union


class ConceptType(Enum):
    """Types of concepts that can be stored in LabMemo."""
    
    PROCEDURE = "procedure"      # Executable steps (e.g., GradualHeating)
    RULE = "rule"                # If-then relationships (e.g., ToxicCombination)
    STRATEGY = "strategy"        # High-level approaches (e.g., ControlledExperiment)
    PRECAUTION = "precaution"    # Safety constraints (e.g., AvoidOverheating)


class Severity(Enum):
    """Severity levels for safety rules and violations."""
    
    INFO = "info"            # Informational only
    WARNING = "warning"      # Should be addressed
    ERROR = "error"          # Must be fixed before proceeding
    CRITICAL = "critical"    # Immediate halt required


class ParameterType(Enum):
    """Built-in parameter types for typed interfaces."""
    
    # Basic types
    STRING = "string"
    NUMERIC = "numeric"
    INTEGER = "integer"
    FLOAT = "float"
    BOOLEAN = "boolean"
    
    # Scientific types
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"
    VOLUME = "volume"
    MASS = "mass"
    CONCENTRATION = "concentration"
    TIME_DURATION = "time_duration"
    
    # Domain types
    SUBSTANCE = "substance"
    CONTAINER = "container"
    EQUIPMENT = "equipment"
    SOLVENT = "solvent"
    REAGENT = "reagent"
    CATALYST = "catalyst"
    
    # Data types
    TENSOR = "tensor"
    ARRAY = "array"
    WAVEFORM = "waveform"
    SPECTRUM = "spectrum"
    
    # Compound types
    LIST = "list"
    DICT = "dict"
    CONCEPT = "concept"  # Reference to another concept
    
    # Special
    ANY = "any"


@dataclass
class Constraint:
    """Constraint on a parameter value."""
    
    constraint_type: str  # "min", "max", "range", "enum", "regex", "custom"
    value: Any
    message: Optional[str] = None
    
    def validate(self, value: Any) -> bool:
        """Check if value satisfies this constraint."""
        if self.constraint_type == "min":
            return value >= self.value
        elif self.constraint_type == "max":
            return value <= self.value
        elif self.constraint_type == "range":
            min_val, max_val = self.value
            return min_val <= value <= max_val
        elif self.constraint_type == "enum":
            return value in self.value
        elif self.constraint_type == "regex":
            import re
            return bool(re.match(self.value, str(value)))
        elif self.constraint_type == "custom":
            # value should be a callable
            return self.value(value)
        return True


@dataclass
class TypedParameter:
    """
    A typed parameter for concept interfaces.
    
    Examples:
        TypedParameter("vessel", ParameterType.CONTAINER)
        TypedParameter("target_temp", ParameterType.TEMPERATURE, 
                      constraints=[Constraint("max", 500)])
        TypedParameter("solvent", ParameterType.SOLVENT,
                      constraints=[Constraint("enum", ["water", "ethanol", "acetone"])])
    """
    
    name: str
    param_type: Union[ParameterType, str]
    description: Optional[str] = None
    constraints: List[Constraint] = field(default_factory=list)
    default_value: Optional[Any] = None
    required: bool = True
    unit: Optional[str] = None  # e.g., "°C", "mL", "g"
    
    def validate(self, value: Any) -> tuple[bool, Optional[str]]:
        """
        Validate a value against this parameter's type and constraints.
        
        Returns:
            (is_valid, error_message)
        """
        # Check required
        if value is None:
            if self.required and self.default_value is None:
                return False, f"Parameter '{self.name}' is required"
            return True, None
        
        # Check type (basic validation)
        if isinstance(self.param_type, ParameterType):
            if not self._check_type(value):
                return False, f"Parameter '{self.name}' has invalid type"
        
        # Check constraints
        for constraint in self.constraints:
            if not constraint.validate(value):
                msg = constraint.message or f"Constraint '{constraint.constraint_type}' violated for '{self.name}'"
                return False, msg
        
        return True, None
    
    def _check_type(self, value: Any) -> bool:
        """Basic type checking."""
        if self.param_type == ParameterType.ANY:
            return True
        elif self.param_type in (ParameterType.STRING,):
            return isinstance(value, str)
        elif self.param_type in (ParameterType.INTEGER,):
            return isinstance(value, int) and not isinstance(value, bool)
        elif self.param_type in (ParameterType.FLOAT, ParameterType.NUMERIC,
                                  ParameterType.TEMPERATURE, ParameterType.PRESSURE,
                                  ParameterType.VOLUME, ParameterType.MASS,
                                  ParameterType.CONCENTRATION, ParameterType.TIME_DURATION):
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        elif self.param_type == ParameterType.BOOLEAN:
            return isinstance(value, bool)
        elif self.param_type in (ParameterType.LIST, ParameterType.ARRAY):
            return isinstance(value, (list, tuple))
        elif self.param_type == ParameterType.DICT:
            return isinstance(value, dict)
        # For domain types, accept strings (identifiers) or dicts (full objects)
        return True
    
    def to_dict(self) -> Dict:
        """Serialize to dictionary."""
        return {
            "name": self.name,
            "param_type": self.param_type.value if isinstance(self.param_type, ParameterType) else self.param_type,
            "description": self.description,
            "constraints": [{"type": c.constraint_type, "value": c.value} for c in self.constraints],
            "default_value": self.default_value,
            "required": self.required,
            "unit": self.unit,
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "TypedParameter":
        """Deserialize from dictionary."""
        constraints = [
            Constraint(c["type"], c["value"]) 
            for c in data.get("constraints", [])
        ]
        param_type = data["param_type"]
        try:
            param_type = ParameterType(param_type)
        except ValueError:
            pass  # Keep as string for custom types
        
        return cls(
            name=data["name"],
            param_type=param_type,
            description=data.get("description"),
            constraints=constraints,
            default_value=data.get("default_value"),
            required=data.get("required", True),
            unit=data.get("unit"),
        )


@dataclass
class ValidationResult:
    """Result of validating a concept or plan."""
    
    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    info: List[str] = field(default_factory=list)
    
    def add_error(self, message: str):
        self.errors.append(message)
        self.is_valid = False
    
    def add_warning(self, message: str):
        self.warnings.append(message)
    
    def add_info(self, message: str):
        self.info.append(message)
    
    def merge(self, other: "ValidationResult"):
        """Merge another validation result into this one."""
        self.errors.extend(other.errors)
        self.warnings.extend(other.warnings)
        self.info.extend(other.info)
        if not other.is_valid:
            self.is_valid = False


# Pre-defined common parameter templates
COMMON_PARAMETERS = {
    "temperature": TypedParameter(
        "temperature", ParameterType.TEMPERATURE,
        description="Temperature in Celsius",
        unit="°C",
        constraints=[Constraint("range", (-273.15, 10000))]
    ),
    "pressure": TypedParameter(
        "pressure", ParameterType.PRESSURE,
        description="Pressure in atmospheres",
        unit="atm",
        constraints=[Constraint("min", 0)]
    ),
    "volume": TypedParameter(
        "volume", ParameterType.VOLUME,
        description="Volume in milliliters",
        unit="mL",
        constraints=[Constraint("min", 0)]
    ),
    "duration": TypedParameter(
        "duration", ParameterType.TIME_DURATION,
        description="Duration in seconds",
        unit="s",
        constraints=[Constraint("min", 0)]
    ),
}


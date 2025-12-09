"""
LabMemo Digital Twin Simulation

Run plans in simulation before real execution for safety verification.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
from enum import Enum
import logging

from ..architecture import Plan, PlanStep

logger = logging.getLogger(__name__)


class SimulationStatus(Enum):
    """Status of a simulation run."""
    
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


@dataclass
class SimulationState:
    """State of the simulated environment."""
    
    variables: Dict[str, Any] = field(default_factory=dict)
    time: float = 0.0
    
    # Physical state
    temperature: float = 25.0  # Celsius
    pressure: float = 1.0      # atm
    
    # History
    history: List[Dict] = field(default_factory=list)
    
    def update(self, updates: Dict[str, Any]):
        """Update state variables."""
        self.variables.update(updates)
        self.history.append({
            "time": self.time,
            "updates": updates.copy(),
        })
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get a state variable."""
        return self.variables.get(key, default)


@dataclass
class SimulationResult:
    """Result of a simulation run."""
    
    status: SimulationStatus
    final_state: SimulationState
    
    # Outcomes
    outputs: Dict[str, Any] = field(default_factory=dict)
    success: bool = True
    error: Optional[str] = None
    
    # Analysis
    warnings: List[str] = field(default_factory=list)
    violations: List[str] = field(default_factory=list)
    
    # Performance
    steps_executed: int = 0
    simulation_time: float = 0.0


class DigitalTwin:
    """
    Digital twin for simulating experimental plans.
    
    The digital twin provides a safe environment to test plans
    before real execution. It models physical constraints and
    can detect potential issues.
    
    Example:
        twin = DigitalTwin()
        
        # Configure physical model
        twin.set_model("wave_equation", wave_simulator)
        
        # Run plan in simulation
        result = twin.simulate(plan, initial_state)
        
        if result.success:
            print("Plan is safe to execute")
        else:
            print(f"Issues found: {result.violations}")
    """
    
    def __init__(self):
        """Initialize the digital twin."""
        self._models: Dict[str, Callable] = {}
        self._constraints: List[Callable] = []
        
        # Default physical constraints
        self._add_default_constraints()
    
    def _add_default_constraints(self):
        """Add default physical constraints."""
        
        # Temperature bounds
        def check_temperature(state: SimulationState) -> Optional[str]:
            if state.temperature < -273.15:
                return "Temperature below absolute zero"
            if state.temperature > 3000:
                return "Temperature exceeds safe limit (3000°C)"
            return None
        
        # Pressure bounds
        def check_pressure(state: SimulationState) -> Optional[str]:
            if state.pressure < 0:
                return "Negative pressure not physical"
            if state.pressure > 1000:
                return "Pressure exceeds safe limit (1000 atm)"
            return None
        
        self._constraints.append(check_temperature)
        self._constraints.append(check_pressure)
    
    def set_model(self, name: str, model: Callable):
        """
        Register a simulation model.
        
        Args:
            name: Model identifier
            model: Callable(state, inputs) -> outputs
        """
        self._models[name] = model
    
    def add_constraint(self, constraint: Callable):
        """
        Add a constraint checker.
        
        Args:
            constraint: Callable(state) -> Optional[str]
                       Returns error message if violated, None if OK
        """
        self._constraints.append(constraint)
    
    def simulate(
        self,
        plan: Plan,
        initial_state: Optional[SimulationState] = None,
        max_steps: int = 100,
    ) -> SimulationResult:
        """
        Simulate a plan execution.
        
        Args:
            plan: The plan to simulate
            initial_state: Starting state (default: fresh state)
            max_steps: Maximum simulation steps
            
        Returns:
            SimulationResult with outcomes and analysis
        """
        state = initial_state or SimulationState()
        warnings = []
        violations = []
        steps_executed = 0
        
        try:
            for step in plan.steps:
                if steps_executed >= max_steps:
                    warnings.append(f"Simulation truncated at {max_steps} steps")
                    break
                
                # Simulate step
                step_result = self._simulate_step(step, state)
                
                if step_result.get("error"):
                    violations.append(f"Step {step.concept_name}: {step_result['error']}")
                    return SimulationResult(
                        status=SimulationStatus.FAILED,
                        final_state=state,
                        outputs=step_result.get("outputs", {}),
                        success=False,
                        error=step_result["error"],
                        warnings=warnings,
                        violations=violations,
                        steps_executed=steps_executed,
                    )
                
                # Update state with outputs
                state.update(step_result.get("outputs", {}))
                state.time += step_result.get("duration", 1.0)
                
                # Check constraints
                for constraint in self._constraints:
                    violation = constraint(state)
                    if violation:
                        violations.append(violation)
                
                steps_executed += 1
            
            # Determine success
            success = len(violations) == 0
            status = SimulationStatus.COMPLETED if success else SimulationStatus.FAILED
            
            return SimulationResult(
                status=status,
                final_state=state,
                outputs=state.variables,
                success=success,
                warnings=warnings,
                violations=violations,
                steps_executed=steps_executed,
                simulation_time=state.time,
            )
            
        except Exception as e:
            logger.error(f"Simulation error: {e}")
            return SimulationResult(
                status=SimulationStatus.FAILED,
                final_state=state,
                success=False,
                error=str(e),
                warnings=warnings,
                violations=violations,
                steps_executed=steps_executed,
            )
    
    def _simulate_step(
        self,
        step: PlanStep,
        state: SimulationState,
    ) -> Dict[str, Any]:
        """Simulate a single plan step."""
        
        # Resolve input values
        resolved_inputs = {}
        for name, value in step.inputs.items():
            if isinstance(value, str) and value.startswith("$"):
                # Reference to state variable
                var_name = value[1:]
                resolved_inputs[name] = state.get(var_name, value)
            else:
                resolved_inputs[name] = value
        
        # Check for registered model
        model_name = step.concept_name.lower()
        if model_name in self._models:
            try:
                outputs = self._models[model_name](state, resolved_inputs)
                return {"outputs": outputs, "duration": 1.0}
            except Exception as e:
                return {"error": str(e)}
        
        # Default simulation: just pass through inputs as outputs
        outputs = {}
        for name in step.outputs:
            if name in resolved_inputs:
                outputs[name] = resolved_inputs[name]
            else:
                outputs[name] = f"simulated_{name}"
        
        return {"outputs": outputs, "duration": 1.0}
    
    def compare_results(
        self,
        simulated: SimulationResult,
        expected: Dict[str, Any],
        tolerance: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Compare simulated results with expected outcomes.
        
        Args:
            simulated: Simulation result
            expected: Expected values
            tolerance: Acceptable difference for numeric values
            
        Returns:
            Comparison report
        """
        matches = []
        mismatches = []
        
        for key, expected_value in expected.items():
            actual_value = simulated.outputs.get(key)
            
            if actual_value is None:
                mismatches.append({
                    "key": key,
                    "expected": expected_value,
                    "actual": None,
                    "reason": "Missing output",
                })
                continue
            
            # Compare values
            if isinstance(expected_value, (int, float)) and isinstance(actual_value, (int, float)):
                diff = abs(expected_value - actual_value)
                if diff <= abs(expected_value) * tolerance:
                    matches.append(key)
                else:
                    mismatches.append({
                        "key": key,
                        "expected": expected_value,
                        "actual": actual_value,
                        "reason": f"Difference {diff} exceeds tolerance",
                    })
            elif expected_value == actual_value:
                matches.append(key)
            else:
                mismatches.append({
                    "key": key,
                    "expected": expected_value,
                    "actual": actual_value,
                    "reason": "Value mismatch",
                })
        
        return {
            "match_rate": len(matches) / max(len(expected), 1),
            "matches": matches,
            "mismatches": mismatches,
            "passed": len(mismatches) == 0,
        }


# Pre-built models for common simulations
def wave_equation_model(state: SimulationState, inputs: Dict) -> Dict:
    """Simple wave equation simulation model."""
    wave_speed = inputs.get("wave_speed", 1.0)
    damping = inputs.get("damping", 0.1)
    
    # Simple evolution
    return {
        "wave_speed": wave_speed,
        "damping": damping,
        "amplitude": 1.0 * (1 - damping * state.time),
    }


def heating_model(state: SimulationState, inputs: Dict) -> Dict:
    """Simple heating simulation model."""
    target_temp = inputs.get("target_temp", 100)
    heating_rate = inputs.get("heating_rate", 10)  # °C/min
    
    # Update temperature
    duration = 1.0  # minutes
    temp_change = min(heating_rate * duration, target_temp - state.temperature)
    state.temperature += temp_change
    
    return {
        "final_temp": state.temperature,
        "reached_target": state.temperature >= target_temp,
    }


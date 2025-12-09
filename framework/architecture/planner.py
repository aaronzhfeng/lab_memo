"""
LabMemo Planner Component

The Planner decomposes high-level experimental goals into sequences of
concept-level operations. It uses the memory store to identify relevant
concepts and constructs executable plans.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid

from ..core import (
    Concept,
    ConceptType,
    Query,
    MemoryStore,
    ValidationResult,
)


@dataclass
class PlanStep:
    """A single step in an experimental plan."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Which concept to apply
    concept_id: str = ""
    concept_name: str = ""
    
    # Input bindings: param_name -> value or reference
    inputs: Dict[str, Any] = field(default_factory=dict)
    
    # Output bindings: param_name -> variable name for later steps
    outputs: Dict[str, str] = field(default_factory=dict)
    
    # Execution metadata
    status: str = "pending"  # "pending", "running", "completed", "failed", "skipped"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    
    # Dependencies
    depends_on: List[str] = field(default_factory=list)  # IDs of prerequisite steps
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "concept_id": self.concept_id,
            "concept_name": self.concept_name,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "depends_on": self.depends_on,
        }


@dataclass
class Plan:
    """An experimental plan consisting of ordered concept applications."""
    
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    
    # Plan content
    goal: str = ""
    steps: List[PlanStep] = field(default_factory=list)
    
    # State
    status: str = "draft"  # "draft", "validated", "running", "completed", "failed"
    current_step: int = 0
    
    # Metadata
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # Execution context - variables produced by steps
    context: Dict[str, Any] = field(default_factory=dict)
    
    def add_step(
        self,
        concept: Concept,
        inputs: Dict[str, Any],
        outputs: Optional[Dict[str, str]] = None,
        depends_on: Optional[List[str]] = None,
    ) -> PlanStep:
        """Add a step to the plan."""
        step = PlanStep(
            concept_id=concept.id,
            concept_name=concept.name,
            inputs=inputs,
            outputs=outputs or {},
            depends_on=depends_on or [],
        )
        self.steps.append(step)
        self.updated_at = datetime.now()
        return step
    
    def get_step(self, step_id: str) -> Optional[PlanStep]:
        """Get a step by ID."""
        for step in self.steps:
            if step.id == step_id:
                return step
        return None
    
    def get_ready_steps(self) -> List[PlanStep]:
        """Get steps that are ready to execute (dependencies satisfied)."""
        completed_ids = {s.id for s in self.steps if s.status == "completed"}
        ready = []
        
        for step in self.steps:
            if step.status != "pending":
                continue
            
            deps_satisfied = all(d in completed_ids for d in step.depends_on)
            if deps_satisfied:
                ready.append(step)
        
        return ready
    
    def is_complete(self) -> bool:
        """Check if all steps are complete."""
        return all(s.status in ("completed", "skipped") for s in self.steps)
    
    def has_failed(self) -> bool:
        """Check if any step has failed."""
        return any(s.status == "failed" for s in self.steps)
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "goal": self.goal,
            "steps": [s.to_dict() for s in self.steps],
            "status": self.status,
            "current_step": self.current_step,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "context": self.context,
        }
    
    def __repr__(self) -> str:
        return f"Plan(goal='{self.goal[:30]}...', steps={len(self.steps)}, status={self.status})"


class Planner:
    """
    The Planner component of the LabMemo architecture.
    
    Responsibilities:
    - Decompose high-level goals into concept-level operations
    - Query memory for relevant concepts
    - Construct executable plans
    - Handle plan templates and patterns
    
    Example:
        planner = Planner(memory_store)
        plan = planner.create_plan(
            goal="Identify wave speed from experimental data",
            constraints={"max_steps": 5}
        )
    """
    
    def __init__(self, memory: MemoryStore):
        """
        Initialize the Planner.
        
        Args:
            memory: The MemoryStore for retrieving concepts
        """
        self.memory = memory
        self._templates: Dict[str, Plan] = {}
    
    def create_plan(
        self,
        goal: str,
        domain: Optional[str] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Plan:
        """
        Create a plan to achieve the given goal.
        
        This is a basic implementation that finds relevant concepts
        and chains them together. More sophisticated planning would
        use an LLM or search algorithm.
        
        Args:
            goal: High-level description of what to achieve
            domain: Optional domain to filter concepts
            constraints: Optional constraints (max_steps, required_concepts, etc.)
            
        Returns:
            A Plan object
        """
        constraints = constraints or {}
        max_steps = constraints.get("max_steps", 10)
        
        plan = Plan(goal=goal)
        
        # Extract cues from goal (simple keyword extraction)
        cues = self._extract_cues(goal)
        
        # Query for relevant concepts
        query = Query(
            relevance_cues=cues,
            domains=[domain] if domain else None,
            concept_types=[ConceptType.PROCEDURE, ConceptType.STRATEGY],
            limit=max_steps,
        )
        results = self.memory.read(query)
        
        # Add concepts as steps (simple linear plan)
        prev_step_id = None
        for concept in results.concepts:
            if len(plan.steps) >= max_steps:
                break
            
            # Create input bindings from context or defaults
            inputs = {}
            for param in concept.inputs:
                if param.default_value is not None:
                    inputs[param.name] = param.default_value
                elif param.name in plan.context:
                    inputs[param.name] = f"${param.name}"  # Reference
            
            # Create output bindings
            outputs = {p.name: p.name for p in concept.outputs}
            
            depends = [prev_step_id] if prev_step_id else []
            step = plan.add_step(concept, inputs, outputs, depends)
            prev_step_id = step.id
        
        return plan
    
    def _extract_cues(self, text: str) -> List[str]:
        """Extract relevance cues from text (simple implementation)."""
        # Simple keyword extraction - in production, use NLP
        stopwords = {'the', 'a', 'an', 'to', 'from', 'for', 'with', 'and', 'or', 'in', 'on'}
        words = text.lower().split()
        cues = [w.strip('.,!?') for w in words if w.lower() not in stopwords and len(w) > 2]
        return cues[:10]  # Limit cues
    
    def create_plan_from_template(
        self,
        template_name: str,
        bindings: Dict[str, Any],
    ) -> Plan:
        """
        Create a plan from a registered template.
        
        Args:
            template_name: Name of the template
            bindings: Variable bindings for the template
            
        Returns:
            A new Plan instantiated from the template
        """
        if template_name not in self._templates:
            raise KeyError(f"Template not found: {template_name}")
        
        template = self._templates[template_name]
        plan = Plan(goal=template.goal)
        
        # Copy steps with bound variables
        for step in template.steps:
            new_inputs = {}
            for name, value in step.inputs.items():
                if isinstance(value, str) and value.startswith("$"):
                    var_name = value[1:]
                    new_inputs[name] = bindings.get(var_name, value)
                else:
                    new_inputs[name] = value
            
            new_step = PlanStep(
                concept_id=step.concept_id,
                concept_name=step.concept_name,
                inputs=new_inputs,
                outputs=step.outputs.copy(),
                depends_on=step.depends_on.copy(),
            )
            plan.steps.append(new_step)
        
        return plan
    
    def register_template(self, name: str, plan: Plan):
        """Register a plan as a reusable template."""
        self._templates[name] = plan
    
    def validate_plan(self, plan: Plan) -> ValidationResult:
        """
        Validate a plan before execution.
        
        Checks:
        - All referenced concepts exist
        - Input/output types are compatible
        - Dependencies form a DAG
        - Required inputs are provided
        """
        result = ValidationResult(is_valid=True)
        
        # Check concepts exist
        for step in plan.steps:
            concept = self.memory.get(step.concept_id)
            if not concept:
                result.add_error(f"Step {step.id}: Concept not found: {step.concept_id}")
                continue
            
            # Check required inputs
            for param in concept.inputs:
                if param.required and param.name not in step.inputs:
                    if param.default_value is None:
                        result.add_error(
                            f"Step {step.id}: Missing required input: {param.name}"
                        )
        
        # Check for dependency cycles
        if self._has_cycle(plan):
            result.add_error("Plan has circular dependencies")
        
        # Check dependencies exist
        step_ids = {s.id for s in plan.steps}
        for step in plan.steps:
            for dep in step.depends_on:
                if dep not in step_ids:
                    result.add_error(f"Step {step.id}: Unknown dependency: {dep}")
        
        return result
    
    def _has_cycle(self, plan: Plan) -> bool:
        """Check if the plan's dependency graph has cycles."""
        # Build adjacency list
        graph = {s.id: s.depends_on for s in plan.steps}
        visited = set()
        rec_stack = set()
        
        def dfs(node):
            visited.add(node)
            rec_stack.add(node)
            
            for neighbor in graph.get(node, []):
                if neighbor not in visited:
                    if dfs(neighbor):
                        return True
                elif neighbor in rec_stack:
                    return True
            
            rec_stack.remove(node)
            return False
        
        for node in graph:
            if node not in visited:
                if dfs(node):
                    return True
        
        return False
    
    def explain_plan(self, plan: Plan) -> str:
        """Generate a human-readable explanation of the plan."""
        lines = [f"Plan: {plan.goal}", "=" * 50, ""]
        
        for i, step in enumerate(plan.steps, 1):
            concept = self.memory.get(step.concept_id)
            concept_desc = concept.description if concept else "Unknown concept"
            
            lines.append(f"Step {i}: {step.concept_name}")
            lines.append(f"  Description: {concept_desc}")
            
            if step.inputs:
                lines.append(f"  Inputs: {step.inputs}")
            if step.outputs:
                lines.append(f"  Outputs: {list(step.outputs.keys())}")
            if step.depends_on:
                lines.append(f"  Depends on: {step.depends_on}")
            
            lines.append("")
        
        return "\n".join(lines)


"""
LabMemo Verifier Component

The Verifier checks plans and actions against safety rules, type constraints,
and domain-specific requirements before execution.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
from enum import Enum
import logging

from ..core import (
    Concept,
    SafetyRule,
    ConceptType,
    MemoryStore,
    ValidationResult,
    Severity,
)
from .planner import Plan, PlanStep

logger = logging.getLogger(__name__)


class VerificationLevel(Enum):
    """Levels of verification strictness."""
    
    MINIMAL = "minimal"      # Only critical safety checks
    STANDARD = "standard"    # Safety + type checks
    STRICT = "strict"        # Full verification including domain rules
    PARANOID = "paranoid"    # Maximum verification, may reject valid plans


@dataclass
class Violation:
    """A safety or constraint violation."""
    
    rule_name: str
    severity: Severity
    message: str
    step_id: Optional[str] = None
    context: Dict[str, Any] = field(default_factory=dict)
    
    def __str__(self):
        loc = f" (step {self.step_id})" if self.step_id else ""
        return f"[{self.severity.value.upper()}]{loc} {self.rule_name}: {self.message}"


@dataclass
class VerificationResult:
    """Result of a verification operation."""
    
    is_safe: bool
    violations: List[Violation] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checked_rules: int = 0
    verification_time_ms: float = 0.0
    
    @property
    def has_critical(self) -> bool:
        """Check if there are critical violations."""
        return any(v.severity == Severity.CRITICAL for v in self.violations)
    
    @property
    def has_errors(self) -> bool:
        """Check if there are error-level violations."""
        return any(v.severity in (Severity.CRITICAL, Severity.ERROR) for v in self.violations)
    
    def summary(self) -> str:
        """Get a summary of the verification result."""
        if self.is_safe:
            return f"✓ Verified safe ({self.checked_rules} rules checked)"
        
        critical = sum(1 for v in self.violations if v.severity == Severity.CRITICAL)
        errors = sum(1 for v in self.violations if v.severity == Severity.ERROR)
        warnings = sum(1 for v in self.violations if v.severity == Severity.WARNING)
        
        parts = []
        if critical:
            parts.append(f"{critical} critical")
        if errors:
            parts.append(f"{errors} errors")
        if warnings:
            parts.append(f"{warnings} warnings")
        
        return f"✗ Verification failed: {', '.join(parts)}"


class Verifier:
    """
    The Verifier component of the LabMemo architecture.
    
    Responsibilities:
    - Check plans against safety rules
    - Validate type constraints
    - Enforce domain-specific requirements
    - Gate execution based on verification results
    
    Example:
        verifier = Verifier(memory_store)
        
        result = verifier.verify_plan(plan, context)
        if not result.is_safe:
            print(result.summary())
            for violation in result.violations:
                print(f"  - {violation}")
    """
    
    def __init__(
        self,
        memory: MemoryStore,
        level: VerificationLevel = VerificationLevel.STANDARD,
    ):
        """
        Initialize the Verifier.
        
        Args:
            memory: The MemoryStore for retrieving safety rules
            level: Verification strictness level
        """
        self.memory = memory
        self.level = level
        self._custom_rules: List[Callable] = []
        
        # Domain-specific limits (examples)
        self._limits = {
            "temperature": {"min": -273.15, "max": 3000},  # Celsius
            "pressure": {"min": 0, "max": 1000},  # atm
            "voltage": {"min": -10000, "max": 10000},  # V
            "duration": {"min": 0, "max": 86400 * 365},  # seconds (1 year max)
        }
    
    def verify_plan(
        self,
        plan: Plan,
        context: Optional[Dict[str, Any]] = None,
    ) -> VerificationResult:
        """
        Verify an entire plan before execution.
        
        Args:
            plan: The plan to verify
            context: Current execution context
            
        Returns:
            VerificationResult with any violations
        """
        import time
        start = time.time()
        
        context = context or {}
        violations = []
        warnings = []
        rules_checked = 0
        
        # Get all safety rules
        safety_rules = self.memory.get_safety_rules()
        
        # Check each step
        for step in plan.steps:
            step_context = {**context, **step.inputs}
            
            # Type constraint checks
            if self.level in (VerificationLevel.STANDARD, VerificationLevel.STRICT, VerificationLevel.PARANOID):
                type_violations = self._check_types(step, step_context)
                violations.extend(type_violations)
            
            # Safety rule checks
            for rule in safety_rules:
                rules_checked += 1
                violation = self._check_safety_rule(rule, step, step_context)
                if violation:
                    violations.append(violation)
            
            # Limit checks
            limit_violations = self._check_limits(step_context, step.id)
            violations.extend(limit_violations)
        
        # Custom rules
        for custom_rule in self._custom_rules:
            try:
                custom_violations = custom_rule(plan, context)
                violations.extend(custom_violations)
                rules_checked += 1
            except Exception as e:
                warnings.append(f"Custom rule failed: {e}")
        
        # Determine if safe (depends on level)
        is_safe = self._determine_safety(violations)
        
        elapsed = (time.time() - start) * 1000
        
        return VerificationResult(
            is_safe=is_safe,
            violations=violations,
            warnings=warnings,
            checked_rules=rules_checked,
            verification_time_ms=elapsed,
        )
    
    def verify_step(
        self,
        step: PlanStep,
        context: Dict[str, Any],
    ) -> VerificationResult:
        """
        Verify a single step before execution.
        
        Args:
            step: The step to verify
            context: Current execution context
            
        Returns:
            VerificationResult
        """
        import time
        start = time.time()
        
        step_context = {**context, **step.inputs}
        violations = []
        rules_checked = 0
        
        # Type checks
        type_violations = self._check_types(step, step_context)
        violations.extend(type_violations)
        
        # Safety rules
        safety_rules = self.memory.get_safety_rules()
        for rule in safety_rules:
            rules_checked += 1
            violation = self._check_safety_rule(rule, step, step_context)
            if violation:
                violations.append(violation)
        
        # Limits
        limit_violations = self._check_limits(step_context, step.id)
        violations.extend(limit_violations)
        
        is_safe = self._determine_safety(violations)
        elapsed = (time.time() - start) * 1000
        
        return VerificationResult(
            is_safe=is_safe,
            violations=violations,
            checked_rules=rules_checked,
            verification_time_ms=elapsed,
        )
    
    def verify_action(
        self,
        action: str,
        parameters: Dict[str, Any],
    ) -> VerificationResult:
        """
        Verify a single action with parameters.
        
        This is a lightweight check for real-time verification.
        
        Args:
            action: Action name/description
            parameters: Action parameters
            
        Returns:
            VerificationResult
        """
        violations = []
        rules_checked = 0
        
        # Check limits
        violations.extend(self._check_limits(parameters))
        
        # Check safety rules that match parameter names
        safety_rules = self.memory.get_safety_rules()
        param_names = set(parameters.keys())
        
        for rule in safety_rules:
            rule_inputs = {p.name for p in rule.inputs}
            # Only check rules where we have all required inputs
            if rule_inputs <= param_names:
                rules_checked += 1
                error = rule.check(parameters)
                if error:
                    violations.append(Violation(
                        rule_name=rule.name,
                        severity=rule.severity,
                        message=error,
                        context=parameters,
                    ))
        
        is_safe = self._determine_safety(violations)
        
        return VerificationResult(
            is_safe=is_safe,
            violations=violations,
            checked_rules=rules_checked,
        )
    
    def _check_types(
        self,
        step: PlanStep,
        context: Dict[str, Any],
    ) -> List[Violation]:
        """Check type constraints for a step."""
        violations = []
        
        # Get the concept
        concept = self.memory.get(step.concept_id)
        if not concept:
            violations.append(Violation(
                rule_name="TypeCheck",
                severity=Severity.ERROR,
                message=f"Unknown concept: {step.concept_id}",
                step_id=step.id,
            ))
            return violations
        
        # Validate inputs
        result = concept.validate_inputs(step.inputs)
        if not result.is_valid:
            for error in result.errors:
                violations.append(Violation(
                    rule_name="TypeCheck",
                    severity=Severity.ERROR,
                    message=error,
                    step_id=step.id,
                ))
        
        for warning in result.warnings:
            violations.append(Violation(
                rule_name="TypeCheck",
                severity=Severity.WARNING,
                message=warning,
                step_id=step.id,
            ))
        
        return violations
    
    def _check_safety_rule(
        self,
        rule: SafetyRule,
        step: PlanStep,
        context: Dict[str, Any],
    ) -> Optional[Violation]:
        """Check a single safety rule against a step."""
        # Check if rule applies (has all required inputs)
        rule_inputs = {p.name for p in rule.inputs}
        context_keys = set(context.keys())
        
        if not rule_inputs <= context_keys:
            return None  # Rule doesn't apply
        
        # Evaluate the rule
        error = rule.check(context)
        if error:
            return Violation(
                rule_name=rule.name,
                severity=rule.severity,
                message=error,
                step_id=step.id,
                context={k: context.get(k) for k in rule_inputs},
            )
        
        return None
    
    def _check_limits(
        self,
        context: Dict[str, Any],
        step_id: Optional[str] = None,
    ) -> List[Violation]:
        """Check physical limits on parameters."""
        violations = []
        
        for param_name, value in context.items():
            if not isinstance(value, (int, float)):
                continue
            
            # Check against known limits
            for limit_type, limits in self._limits.items():
                if limit_type in param_name.lower():
                    if value < limits["min"]:
                        violations.append(Violation(
                            rule_name="PhysicalLimit",
                            severity=Severity.CRITICAL,
                            message=f"{param_name}={value} is below minimum ({limits['min']})",
                            step_id=step_id,
                        ))
                    elif value > limits["max"]:
                        violations.append(Violation(
                            rule_name="PhysicalLimit",
                            severity=Severity.CRITICAL,
                            message=f"{param_name}={value} exceeds maximum ({limits['max']})",
                            step_id=step_id,
                        ))
        
        return violations
    
    def _determine_safety(self, violations: List[Violation]) -> bool:
        """Determine if violations make the plan unsafe."""
        if not violations:
            return True
        
        if self.level == VerificationLevel.MINIMAL:
            # Only critical violations matter
            return not any(v.severity == Severity.CRITICAL for v in violations)
        
        elif self.level == VerificationLevel.STANDARD:
            # Critical and error violations matter
            return not any(v.severity in (Severity.CRITICAL, Severity.ERROR) for v in violations)
        
        elif self.level == VerificationLevel.STRICT:
            # Any violation except info matters
            return not any(v.severity != Severity.INFO for v in violations)
        
        else:  # PARANOID
            # Any violation fails
            return False
    
    def add_custom_rule(self, rule: Callable):
        """
        Add a custom verification rule.
        
        The rule should have signature:
            rule(plan: Plan, context: Dict) -> List[Violation]
        """
        self._custom_rules.append(rule)
    
    def set_limit(self, param_type: str, min_val: float, max_val: float):
        """Set physical limits for a parameter type."""
        self._limits[param_type.lower()] = {"min": min_val, "max": max_val}
    
    def get_limits(self) -> Dict[str, Dict[str, float]]:
        """Get all configured limits."""
        return self._limits.copy()


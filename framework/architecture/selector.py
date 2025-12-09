"""
LabMemo Selector Component

The Selector retrieves relevant concepts from the memory store based on
the current context and task requirements. It implements intelligent
retrieval with ranking and filtering.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
import logging

from ..core import (
    Concept,
    ConceptType,
    Query,
    RetrievalResult,
    MemoryStore,
)

logger = logging.getLogger(__name__)


@dataclass
class SelectionCriteria:
    """Criteria for selecting concepts from memory."""
    
    # What to search for
    query_text: Optional[str] = None
    relevance_cues: List[str] = field(default_factory=list)
    domains: List[str] = field(default_factory=list)
    concept_types: List[ConceptType] = field(default_factory=list)
    
    # Quality filters
    min_confidence: float = 0.5
    min_success_rate: float = 0.0
    
    # Quantity controls
    top_k: int = 5
    diversity_penalty: float = 0.0  # Penalize similar concepts
    
    # Contextual filters
    exclude_ids: List[str] = field(default_factory=list)
    required_inputs: List[str] = field(default_factory=list)  # Must accept these inputs
    required_outputs: List[str] = field(default_factory=list)  # Must produce these outputs


@dataclass
class SelectionResult:
    """Result of a concept selection operation."""
    
    concepts: List[Concept]
    scores: List[float]
    criteria: SelectionCriteria
    
    # Metadata
    total_candidates: int = 0
    selection_time_ms: float = 0.0
    
    @property
    def best(self) -> Optional[Concept]:
        """Get the highest-scoring concept."""
        return self.concepts[0] if self.concepts else None
    
    def top(self, n: int) -> List[Concept]:
        """Get the top N concepts."""
        return self.concepts[:n]


class Selector:
    """
    The Selector component of the LabMemo architecture.
    
    Responsibilities:
    - Retrieve concepts from memory based on context
    - Rank and filter candidates
    - Handle multi-criteria selection
    - Support compositional queries
    
    Example:
        selector = Selector(memory_store)
        
        criteria = SelectionCriteria(
            query_text="heat a substance safely",
            domains=["chemistry"],
            min_confidence=0.8,
            top_k=3,
        )
        
        result = selector.select(criteria)
        best_concept = result.best
    """
    
    def __init__(
        self,
        memory: MemoryStore,
        custom_scorers: Optional[Dict[str, Callable]] = None,
    ):
        """
        Initialize the Selector.
        
        Args:
            memory: The MemoryStore for retrieving concepts
            custom_scorers: Optional custom scoring functions
        """
        self.memory = memory
        self._scorers = custom_scorers or {}
        
    def select(self, criteria: SelectionCriteria) -> SelectionResult:
        """
        Select concepts from memory based on criteria.
        
        Args:
            criteria: Selection criteria specifying what to find
            
        Returns:
            SelectionResult with ranked concepts
        """
        import time
        start = time.time()
        
        # Build query from criteria
        query = Query(
            text=criteria.query_text,
            relevance_cues=criteria.relevance_cues,
            domains=criteria.domains if criteria.domains else None,
            concept_types=criteria.concept_types if criteria.concept_types else None,
            min_confidence=criteria.min_confidence,
            min_success_rate=criteria.min_success_rate,
            limit=criteria.top_k * 3,  # Get extra for filtering
        )
        
        # Retrieve from memory
        results = self.memory.read(query)
        
        # Post-filter
        filtered = self._filter_concepts(results.concepts, criteria)
        
        # Re-score with custom scorers
        scored = self._score_concepts(filtered, criteria)
        
        # Apply diversity if requested
        if criteria.diversity_penalty > 0:
            scored = self._apply_diversity(scored, criteria.diversity_penalty)
        
        # Sort and limit
        scored.sort(key=lambda x: x[1], reverse=True)
        scored = scored[:criteria.top_k]
        
        concepts = [s[0] for s in scored]
        scores = [s[1] for s in scored]
        
        elapsed = (time.time() - start) * 1000
        
        return SelectionResult(
            concepts=concepts,
            scores=scores,
            criteria=criteria,
            total_candidates=len(results.concepts),
            selection_time_ms=elapsed,
        )
    
    def _filter_concepts(
        self,
        concepts: List[Concept],
        criteria: SelectionCriteria,
    ) -> List[Concept]:
        """Apply post-retrieval filters."""
        filtered = []
        
        for concept in concepts:
            # Exclude specific IDs
            if concept.id in criteria.exclude_ids:
                continue
            
            # Check required inputs
            if criteria.required_inputs:
                input_names = {p.name for p in concept.inputs}
                if not all(r in input_names for r in criteria.required_inputs):
                    continue
            
            # Check required outputs
            if criteria.required_outputs:
                output_names = {p.name for p in concept.outputs}
                if not all(r in output_names for r in criteria.required_outputs):
                    continue
            
            filtered.append(concept)
        
        return filtered
    
    def _score_concepts(
        self,
        concepts: List[Concept],
        criteria: SelectionCriteria,
    ) -> List[tuple]:
        """Score concepts using base and custom scorers."""
        scored = []
        
        for concept in concepts:
            # Base score from confidence and success rate
            score = concept.confidence * 0.5 + concept.success_rate * 0.3
            
            # Cue matching bonus
            if criteria.relevance_cues:
                cue_overlap = len(
                    set(c.lower() for c in criteria.relevance_cues) &
                    set(c.lower() for c in concept.relevance_cues)
                )
                score += cue_overlap * 0.1
            
            # Apply custom scorers
            for name, scorer in self._scorers.items():
                try:
                    custom_score = scorer(concept, criteria)
                    score += custom_score
                except Exception as e:
                    logger.warning(f"Custom scorer '{name}' failed: {e}")
            
            scored.append((concept, score))
        
        return scored
    
    def _apply_diversity(
        self,
        scored: List[tuple],
        penalty: float,
    ) -> List[tuple]:
        """Apply diversity penalty to reduce redundancy."""
        if not scored:
            return scored
        
        # Simple diversity: penalize concepts with similar names/cues
        diversified = []
        seen_cues = set()
        
        for concept, score in scored:
            # Count overlap with already selected
            concept_cues = set(c.lower() for c in concept.relevance_cues)
            overlap = len(concept_cues & seen_cues)
            
            # Apply penalty
            adjusted_score = score - (overlap * penalty)
            diversified.append((concept, adjusted_score))
            
            # Add to seen
            seen_cues.update(concept_cues)
        
        return diversified
    
    def select_for_task(
        self,
        task_description: str,
        available_inputs: Dict[str, Any],
        required_outputs: List[str],
        domain: Optional[str] = None,
    ) -> SelectionResult:
        """
        Select concepts that can accomplish a task given available inputs.
        
        This is a convenience method that constructs appropriate criteria.
        
        Args:
            task_description: What needs to be done
            available_inputs: What inputs are available
            required_outputs: What outputs are needed
            domain: Optional domain filter
            
        Returns:
            SelectionResult with suitable concepts
        """
        # Extract cues from task description
        cues = self._extract_cues(task_description)
        
        criteria = SelectionCriteria(
            query_text=task_description,
            relevance_cues=cues,
            domains=[domain] if domain else [],
            concept_types=[ConceptType.PROCEDURE],
            required_inputs=list(available_inputs.keys()),
            required_outputs=required_outputs,
            min_confidence=0.5,
            top_k=5,
        )
        
        return self.select(criteria)
    
    def _extract_cues(self, text: str) -> List[str]:
        """Extract relevance cues from text."""
        stopwords = {'the', 'a', 'an', 'to', 'from', 'for', 'with', 'and', 'or', 'in', 'on', 'is', 'be'}
        words = text.lower().split()
        cues = [w.strip('.,!?') for w in words if w not in stopwords and len(w) > 2]
        return cues[:10]
    
    def select_safety_rules(
        self,
        context: Dict[str, Any],
        domain: Optional[str] = None,
    ) -> List:
        """
        Select applicable safety rules for a given context.
        
        Args:
            context: Current execution context
            domain: Optional domain filter
            
        Returns:
            List of applicable SafetyRules
        """
        from ..core import SafetyRule
        
        # Get all safety rules
        rules = self.memory.get_safety_rules()
        
        # Filter by domain if specified
        if domain:
            rules = [r for r in rules if domain.lower() in [d.lower() for d in r.domain_tags]]
        
        # Filter by relevance to context keys
        context_keys = set(context.keys())
        relevant = []
        
        for rule in rules:
            rule_inputs = {p.name for p in rule.inputs}
            # Rule is relevant if context has any of its inputs
            if rule_inputs & context_keys:
                relevant.append(rule)
        
        return relevant
    
    def add_scorer(self, name: str, scorer: Callable):
        """
        Add a custom scoring function.
        
        The scorer should have signature:
            scorer(concept: Concept, criteria: SelectionCriteria) -> float
        """
        self._scorers[name] = scorer
    
    def remove_scorer(self, name: str):
        """Remove a custom scoring function."""
        self._scorers.pop(name, None)


"""
LabMemo LLM Integration

Optional LLM-powered planning and retrieval enhancement.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
import logging
import os

from ..core import (
    Concept,
    ConceptType,
    MemoryStore,
)
from .planner import Plan, PlanStep

logger = logging.getLogger(__name__)


@dataclass
class LLMConfig:
    """Configuration for LLM integration."""
    
    provider: str = "openai"  # "openai", "anthropic", "local"
    model: str = "gpt-4"
    api_key: Optional[str] = None
    temperature: float = 0.7
    max_tokens: int = 2000
    
    def __post_init__(self):
        # Try to get API key from environment
        if not self.api_key:
            if self.provider == "openai":
                self.api_key = os.environ.get("OPENAI_API_KEY")
            elif self.provider == "anthropic":
                self.api_key = os.environ.get("ANTHROPIC_API_KEY")


class LLMPlanner:
    """
    LLM-powered planning component.
    
    Uses an LLM to decompose goals into concept-level plans,
    leveraging the memory store for grounding.
    
    Example:
        config = LLMConfig(provider="openai", model="gpt-4")
        llm_planner = LLMPlanner(memory, config)
        
        plan = llm_planner.plan(
            goal="Identify wave speed from experimental data",
            context={"available_data": "wave snapshots"}
        )
    """
    
    def __init__(
        self,
        memory: MemoryStore,
        config: Optional[LLMConfig] = None,
    ):
        """
        Initialize the LLM planner.
        
        Args:
            memory: MemoryStore for concept grounding
            config: LLM configuration
        """
        self.memory = memory
        self.config = config or LLMConfig()
        self._client = None
        
        self._init_client()
    
    def _init_client(self):
        """Initialize the LLM client."""
        if not self.config.api_key:
            logger.warning(f"No API key for {self.config.provider}. LLM planning disabled.")
            return
        
        try:
            if self.config.provider == "openai":
                import openai
                self._client = openai.OpenAI(api_key=self.config.api_key)
            elif self.config.provider == "anthropic":
                import anthropic
                self._client = anthropic.Anthropic(api_key=self.config.api_key)
            else:
                logger.warning(f"Unknown provider: {self.config.provider}")
        except ImportError as e:
            logger.warning(f"LLM library not installed: {e}")
        except Exception as e:
            logger.warning(f"Failed to initialize LLM client: {e}")
    
    def plan(
        self,
        goal: str,
        context: Optional[Dict[str, Any]] = None,
        available_concepts: Optional[List[Concept]] = None,
    ) -> Plan:
        """
        Generate a plan using the LLM.
        
        Args:
            goal: High-level goal description
            context: Additional context information
            available_concepts: Concepts to consider (default: query memory)
            
        Returns:
            Generated Plan
        """
        if not self._client:
            logger.warning("LLM client not available. Returning empty plan.")
            return Plan(goal=goal)
        
        # Get available concepts from memory
        if available_concepts is None:
            available_concepts = self._get_relevant_concepts(goal)
        
        # Build prompt
        prompt = self._build_planning_prompt(goal, context, available_concepts)
        
        # Call LLM
        try:
            response = self._call_llm(prompt)
            plan = self._parse_plan_response(goal, response, available_concepts)
            return plan
        except Exception as e:
            logger.error(f"LLM planning failed: {e}")
            return Plan(goal=goal)
    
    def _get_relevant_concepts(self, goal: str) -> List[Concept]:
        """Query memory for relevant concepts."""
        from ..core import Query
        
        query = Query(text=goal, limit=10)
        results = self.memory.read(query)
        return results.concepts
    
    def _build_planning_prompt(
        self,
        goal: str,
        context: Optional[Dict],
        concepts: List[Concept],
    ) -> str:
        """Build the planning prompt."""
        concept_descriptions = []
        for c in concepts:
            inputs = ", ".join(p.name for p in c.inputs)
            outputs = ", ".join(p.name for p in c.outputs)
            concept_descriptions.append(
                f"- {c.name}: {c.description}\n  Inputs: {inputs}\n  Outputs: {outputs}"
            )
        
        concepts_text = "\n".join(concept_descriptions) if concept_descriptions else "No concepts available."
        
        context_text = ""
        if context:
            context_text = f"\nContext:\n{context}"
        
        return f"""You are a scientific experiment planner. Given a goal and available concepts, create a step-by-step plan.

Goal: {goal}
{context_text}

Available Concepts:
{concepts_text}

Create a plan using these concepts. Format your response as:
PLAN:
1. [ConceptName]: [brief description of what this step does]
2. [ConceptName]: [brief description]
...

Only use concepts from the available list. If a goal cannot be achieved with available concepts, say so."""
    
    def _call_llm(self, prompt: str) -> str:
        """Call the LLM API."""
        if self.config.provider == "openai":
            response = self._client.chat.completions.create(
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
            )
            return response.choices[0].message.content
        
        elif self.config.provider == "anthropic":
            response = self._client.messages.create(
                model=self.config.model,
                max_tokens=self.config.max_tokens,
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        
        return ""
    
    def _parse_plan_response(
        self,
        goal: str,
        response: str,
        available_concepts: List[Concept],
    ) -> Plan:
        """Parse LLM response into a Plan object."""
        plan = Plan(goal=goal)
        
        # Simple parsing - look for numbered steps
        lines = response.split("\n")
        concept_map = {c.name.lower(): c for c in available_concepts}
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for "1. ConceptName:" pattern
            import re
            match = re.match(r'\d+\.\s*\[?(\w+)\]?:', line)
            if match:
                concept_name = match.group(1).lower()
                if concept_name in concept_map:
                    concept = concept_map[concept_name]
                    plan.add_step(
                        concept=concept,
                        inputs={},
                        outputs={p.name: p.name for p in concept.outputs},
                    )
        
        return plan
    
    def refine_plan(
        self,
        plan: Plan,
        feedback: str,
    ) -> Plan:
        """
        Refine a plan based on feedback.
        
        Args:
            plan: Current plan
            feedback: Feedback to incorporate (e.g., from Verifier)
            
        Returns:
            Refined plan
        """
        if not self._client:
            return plan
        
        prompt = f"""Refine this experimental plan based on the feedback.

Current Plan:
{self._plan_to_text(plan)}

Feedback:
{feedback}

Provide a refined plan in the same format."""
        
        try:
            response = self._call_llm(prompt)
            # For now, return original plan - full refinement would require more parsing
            return plan
        except Exception as e:
            logger.error(f"Plan refinement failed: {e}")
            return plan
    
    def _plan_to_text(self, plan: Plan) -> str:
        """Convert plan to text representation."""
        lines = [f"Goal: {plan.goal}"]
        for i, step in enumerate(plan.steps, 1):
            lines.append(f"{i}. {step.concept_name}: inputs={step.inputs}")
        return "\n".join(lines)


class LLMRetriever:
    """
    LLM-enhanced concept retrieval.
    
    Uses LLM for query expansion and reasoning-augmented retrieval.
    """
    
    def __init__(
        self,
        memory: MemoryStore,
        config: Optional[LLMConfig] = None,
    ):
        self.memory = memory
        self.config = config or LLMConfig()
        self._client = None
        
        # Initialize client (same as LLMPlanner)
        if self.config.api_key:
            try:
                if self.config.provider == "openai":
                    import openai
                    self._client = openai.OpenAI(api_key=self.config.api_key)
            except Exception as e:
                logger.warning(f"Failed to initialize LLM client: {e}")
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Concept]:
        """
        Retrieve concepts using LLM-enhanced search.
        
        Args:
            query: Natural language query
            top_k: Number of concepts to return
            
        Returns:
            List of relevant concepts
        """
        # First, try query expansion
        expanded_queries = self.expand_query(query)
        
        # Retrieve for each expanded query
        all_concepts = []
        seen_ids = set()
        
        from ..core import Query
        
        for q in expanded_queries:
            results = self.memory.read(Query(text=q, limit=top_k))
            for concept in results.concepts:
                if concept.id not in seen_ids:
                    all_concepts.append(concept)
                    seen_ids.add(concept.id)
        
        # Rank and return top_k
        return all_concepts[:top_k]
    
    def expand_query(self, query: str) -> List[str]:
        """
        Expand query using LLM.
        
        Args:
            query: Original query
            
        Returns:
            List of expanded queries
        """
        if not self._client:
            return [query]
        
        prompt = f"""Given this scientific query, generate 3 alternative phrasings that might help find relevant concepts:

Query: {query}

Provide alternatives as a numbered list:
1.
2.
3."""
        
        try:
            if self.config.provider == "openai":
                response = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.7,
                    max_tokens=200,
                )
                text = response.choices[0].message.content
                
                # Parse alternatives
                alternatives = [query]
                for line in text.split("\n"):
                    line = line.strip()
                    if line and line[0].isdigit():
                        # Remove number prefix
                        alt = line.lstrip("0123456789.").strip()
                        if alt:
                            alternatives.append(alt)
                
                return alternatives[:4]
        except Exception as e:
            logger.warning(f"Query expansion failed: {e}")
        
        return [query]


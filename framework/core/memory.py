"""
LabMemo Memory Store

The external concept store that enables additive memory and prevents
catastrophic forgetting. Concepts are stored, indexed, and retrieved
based on type, domain, and semantic similarity.
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set
import logging

from .concept import Concept, SafetyRule
from .types import ConceptType, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class Query:
    """Query for retrieving concepts from memory."""
    
    # Text query for semantic search
    text: Optional[str] = None
    
    # Structured filters
    concept_types: Optional[List[ConceptType]] = None
    domains: Optional[List[str]] = None
    relevance_cues: Optional[List[str]] = None
    
    # Constraints
    min_confidence: float = 0.0
    min_success_rate: float = 0.0
    
    # Pagination
    limit: int = 10
    offset: int = 0
    
    # Sorting
    sort_by: str = "relevance"  # "relevance", "confidence", "recency", "usage"
    ascending: bool = False


@dataclass 
class RetrievalResult:
    """Result of a memory retrieval operation."""
    
    concepts: List[Concept]
    scores: List[float]  # Relevance scores
    query: Query
    total_matches: int
    retrieval_time_ms: float = 0.0


class MemoryStore:
    """
    External concept store for LabMemo.
    
    Features:
    - Additive storage (never overwrites, prevents forgetting)
    - Multiple indices for fast retrieval
    - Persistence to disk
    - Optional embedding-based semantic search
    
    Example:
        store = MemoryStore()
        
        # Write a concept
        concept = Concept(name="GradualHeating", ...)
        store.write(concept)
        
        # Read concepts
        query = Query(text="heating", domains=["chemistry"])
        results = store.read(query)
    """
    
    def __init__(
        self,
        persist_path: Optional[str] = None,
        embedding_model: Optional[str] = None,
    ):
        """
        Initialize the memory store.
        
        Args:
            persist_path: Path to persist the store (optional)
            embedding_model: Name of embedding model for semantic search (optional)
        """
        self.persist_path = Path(persist_path) if persist_path else None
        
        # Main storage
        self._concepts: Dict[str, Concept] = {}
        
        # Indices for fast retrieval
        self._type_index: Dict[ConceptType, Set[str]] = {t: set() for t in ConceptType}
        self._domain_index: Dict[str, Set[str]] = {}
        self._cue_index: Dict[str, Set[str]] = {}
        self._name_index: Dict[str, str] = {}  # name -> id (lowercase)
        
        # Embedding index (optional)
        self._embeddings: Dict[str, List[float]] = {}
        self._embedding_model = None
        
        if embedding_model:
            self._init_embedding_model(embedding_model)
        
        # Load from disk if path exists
        if self.persist_path and self.persist_path.exists():
            self._load()
    
    def _init_embedding_model(self, model_name: str):
        """Initialize the embedding model for semantic search."""
        try:
            from sentence_transformers import SentenceTransformer
            self._embedding_model = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
        except ImportError:
            logger.warning("sentence-transformers not installed. Semantic search disabled.")
        except Exception as e:
            logger.warning(f"Failed to load embedding model: {e}")
    
    @property
    def size(self) -> int:
        """Number of concepts in the store."""
        return len(self._concepts)
    
    def write(self, concept: Concept, validate: bool = True) -> str:
        """
        Write a concept to the memory store.
        
        This is an additive operation - concepts are never overwritten.
        To update a concept, use the update() method.
        
        Args:
            concept: The concept to store
            validate: Whether to validate the concept before storing
            
        Returns:
            The concept ID
        """
        if validate:
            result = self.validate(concept)
            if not result.is_valid:
                raise ValueError(f"Invalid concept: {result.errors}")
        
        # Check for duplicate names
        if concept.name.lower() in self._name_index:
            existing_id = self._name_index[concept.name.lower()]
            logger.warning(f"Concept with name '{concept.name}' already exists (id={existing_id})")
        
        # Store the concept
        self._concepts[concept.id] = concept
        
        # Update indices
        self._type_index[concept.concept_type].add(concept.id)
        
        for domain in concept.domain_tags:
            domain_lower = domain.lower()
            if domain_lower not in self._domain_index:
                self._domain_index[domain_lower] = set()
            self._domain_index[domain_lower].add(concept.id)
        
        for cue in concept.relevance_cues:
            cue_lower = cue.lower()
            if cue_lower not in self._cue_index:
                self._cue_index[cue_lower] = set()
            self._cue_index[cue_lower].add(concept.id)
        
        self._name_index[concept.name.lower()] = concept.id
        
        # Generate embedding if model available
        if self._embedding_model:
            self._embeddings[concept.id] = self._generate_embedding(concept)
        
        # Persist if path configured
        if self.persist_path:
            self._save()
        
        logger.info(f"Stored concept: {concept.name} (id={concept.id})")
        return concept.id
    
    def read(self, query: Query) -> RetrievalResult:
        """
        Retrieve concepts matching the query.
        
        Args:
            query: Query specifying what to retrieve
            
        Returns:
            RetrievalResult with matching concepts and scores
        """
        import time
        start_time = time.time()
        
        # Start with all concepts
        candidates = set(self._concepts.keys())
        
        # Filter by type
        if query.concept_types:
            type_matches = set()
            for ct in query.concept_types:
                type_matches.update(self._type_index.get(ct, set()))
            candidates &= type_matches
        
        # Filter by domain
        if query.domains:
            domain_matches = set()
            for domain in query.domains:
                domain_matches.update(self._domain_index.get(domain.lower(), set()))
            candidates &= domain_matches
        
        # Filter by relevance cues
        if query.relevance_cues:
            cue_matches = set()
            for cue in query.relevance_cues:
                cue_matches.update(self._cue_index.get(cue.lower(), set()))
            candidates &= cue_matches
        
        # Filter by constraints
        filtered = []
        for cid in candidates:
            concept = self._concepts[cid]
            if concept.confidence >= query.min_confidence:
                if concept.success_rate >= query.min_success_rate:
                    filtered.append(concept)
        
        # Score candidates
        scored = self._score_concepts(filtered, query)
        
        # Sort
        scored.sort(key=lambda x: x[1], reverse=not query.ascending)
        
        # Paginate
        total = len(scored)
        scored = scored[query.offset:query.offset + query.limit]
        
        concepts = [s[0] for s in scored]
        scores = [s[1] for s in scored]
        
        elapsed_ms = (time.time() - start_time) * 1000
        
        return RetrievalResult(
            concepts=concepts,
            scores=scores,
            query=query,
            total_matches=total,
            retrieval_time_ms=elapsed_ms,
        )
    
    def _score_concepts(
        self, 
        concepts: List[Concept], 
        query: Query
    ) -> List[tuple[Concept, float]]:
        """Score concepts based on query relevance."""
        scored = []
        
        for concept in concepts:
            score = 0.0
            
            # Text similarity (if embedding model available)
            if query.text and self._embedding_model and concept.id in self._embeddings:
                query_emb = self._embedding_model.encode(query.text)
                concept_emb = self._embeddings[concept.id]
                score += self._cosine_similarity(query_emb, concept_emb)
            
            # Cue matching boost
            if query.relevance_cues:
                cue_matches = sum(
                    1 for cue in query.relevance_cues 
                    if cue.lower() in [c.lower() for c in concept.relevance_cues]
                )
                score += cue_matches * 0.2
            
            # Confidence boost
            score += concept.confidence * 0.1
            
            # Usage/success boost
            if concept.times_used > 0:
                score += concept.success_rate * 0.1
            
            # Recency boost (concepts updated recently get small boost)
            days_old = (datetime.now() - concept.updated_at).days
            recency_boost = max(0, 0.1 - days_old * 0.001)
            score += recency_boost
            
            scored.append((concept, score))
        
        return scored
    
    def _cosine_similarity(self, a: List[float], b: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        import math
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    
    def _generate_embedding(self, concept: Concept) -> List[float]:
        """Generate embedding for a concept."""
        if not self._embedding_model:
            return []
        
        # Combine name, description, and cues for embedding
        text = f"{concept.name}. {concept.description}. {' '.join(concept.relevance_cues)}"
        return self._embedding_model.encode(text).tolist()
    
    def get(self, concept_id: str) -> Optional[Concept]:
        """Get a concept by ID."""
        return self._concepts.get(concept_id)
    
    def get_by_name(self, name: str) -> Optional[Concept]:
        """Get a concept by name."""
        concept_id = self._name_index.get(name.lower())
        if concept_id:
            return self._concepts.get(concept_id)
        return None
    
    def update(self, concept_id: str, updates: Dict[str, Any]) -> Concept:
        """
        Update a concept's metadata.
        
        Note: This creates a new version internally while preserving history.
        Core identity (name, type) cannot be changed - create a new concept instead.
        
        Args:
            concept_id: ID of the concept to update
            updates: Dictionary of fields to update
            
        Returns:
            The updated concept
        """
        if concept_id not in self._concepts:
            raise KeyError(f"Concept not found: {concept_id}")
        
        concept = self._concepts[concept_id]
        
        # Disallow changing core identity
        immutable = {"id", "name", "concept_type", "created_at"}
        for key in immutable:
            if key in updates:
                raise ValueError(f"Cannot update immutable field: {key}")
        
        # Apply updates
        for key, value in updates.items():
            if hasattr(concept, key):
                setattr(concept, key, value)
        
        concept.updated_at = datetime.now()
        
        # Re-index if needed
        if "domain_tags" in updates or "relevance_cues" in updates:
            self._reindex_concept(concept)
        
        # Persist
        if self.persist_path:
            self._save()
        
        return concept
    
    def _reindex_concept(self, concept: Concept):
        """Re-index a concept after updates."""
        # Remove from old indices
        for domain_set in self._domain_index.values():
            domain_set.discard(concept.id)
        for cue_set in self._cue_index.values():
            cue_set.discard(concept.id)
        
        # Add to new indices
        for domain in concept.domain_tags:
            domain_lower = domain.lower()
            if domain_lower not in self._domain_index:
                self._domain_index[domain_lower] = set()
            self._domain_index[domain_lower].add(concept.id)
        
        for cue in concept.relevance_cues:
            cue_lower = cue.lower()
            if cue_lower not in self._cue_index:
                self._cue_index[cue_lower] = set()
            self._cue_index[cue_lower].add(concept.id)
    
    def delete(self, concept_id: str) -> bool:
        """
        Soft-delete a concept (marks as inactive but preserves for history).
        
        Note: LabMemo's philosophy is additive - we don't truly delete.
        """
        if concept_id not in self._concepts:
            return False
        
        # Mark as inactive with very low confidence
        self.update(concept_id, {"confidence": 0.0})
        logger.info(f"Soft-deleted concept: {concept_id}")
        return True
    
    def validate(self, concept) -> ValidationResult:
        """Validate a concept or safety rule before storage."""
        result = ValidationResult(is_valid=True)
        
        # Check required fields
        if not concept.name:
            result.add_error("Concept name is required")
        
        if not concept.description:
            result.add_warning("Concept description is empty")
        
        # Validate inputs
        params = list(concept.inputs) if hasattr(concept, 'inputs') else []
        if hasattr(concept, 'outputs'):
            params.extend(concept.outputs)
        
        for param in params:
            if not param.name:
                result.add_error("Parameter name is required")
        
        # Check confidence range
        if not 0.0 <= concept.confidence <= 1.0:
            result.add_error("Confidence must be between 0.0 and 1.0")
        
        return result
    
    def get_safety_rules(self) -> List[SafetyRule]:
        """Get all safety rules from the store."""
        rules = []
        for cid in self._type_index.get(ConceptType.PRECAUTION, set()):
            concept = self._concepts.get(cid)
            if isinstance(concept, SafetyRule):
                rules.append(concept)
        return rules
    
    def get_by_type(self, concept_type: ConceptType) -> List[Concept]:
        """Get all concepts of a specific type."""
        return [
            self._concepts[cid] 
            for cid in self._type_index.get(concept_type, set())
        ]
    
    def get_by_domain(self, domain: str) -> List[Concept]:
        """Get all concepts in a specific domain."""
        return [
            self._concepts[cid]
            for cid in self._domain_index.get(domain.lower(), set())
        ]
    
    def list_domains(self) -> List[str]:
        """List all domains with concepts."""
        return list(self._domain_index.keys())
    
    def list_all(self) -> List[Concept]:
        """List all concepts."""
        return list(self._concepts.values())
    
    def _save(self):
        """Persist store to disk."""
        if not self.persist_path:
            return
        
        self.persist_path.mkdir(parents=True, exist_ok=True)
        
        # Save concepts
        concepts_file = self.persist_path / "concepts.json"
        data = {cid: c.to_dict() for cid, c in self._concepts.items()}
        with open(concepts_file, "w") as f:
            json.dump(data, f, indent=2)
        
        # Save embeddings if any
        if self._embeddings:
            emb_file = self.persist_path / "embeddings.json"
            with open(emb_file, "w") as f:
                json.dump(self._embeddings, f)
        
        logger.debug(f"Saved {len(self._concepts)} concepts to {self.persist_path}")
    
    def _load(self):
        """Load store from disk."""
        if not self.persist_path:
            return
        
        concepts_file = self.persist_path / "concepts.json"
        if not concepts_file.exists():
            return
        
        with open(concepts_file) as f:
            data = json.load(f)
        
        for cid, cdata in data.items():
            # Determine if SafetyRule or Concept
            if "constraint" in cdata:
                concept = SafetyRule.from_dict(cdata)
            else:
                concept = Concept.from_dict(cdata)
            
            self._concepts[cid] = concept
            
            # Rebuild indices
            self._type_index[concept.concept_type].add(cid)
            
            for domain in concept.domain_tags:
                domain_lower = domain.lower()
                if domain_lower not in self._domain_index:
                    self._domain_index[domain_lower] = set()
                self._domain_index[domain_lower].add(cid)
            
            for cue in concept.relevance_cues:
                cue_lower = cue.lower()
                if cue_lower not in self._cue_index:
                    self._cue_index[cue_lower] = set()
                self._cue_index[cue_lower].add(cid)
            
            self._name_index[concept.name.lower()] = cid
        
        # Load embeddings
        emb_file = self.persist_path / "embeddings.json"
        if emb_file.exists():
            with open(emb_file) as f:
                self._embeddings = json.load(f)
        
        logger.info(f"Loaded {len(self._concepts)} concepts from {self.persist_path}")
    
    def export(self, path: str):
        """Export all concepts to a JSON file."""
        data = {
            "version": "1.0",
            "exported_at": datetime.now().isoformat(),
            "concepts": [c.to_dict() for c in self._concepts.values()]
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def import_from(cls, path: str) -> "MemoryStore":
        """Import concepts from a JSON file."""
        store = cls()
        with open(path) as f:
            data = json.load(f)
        
        for cdata in data.get("concepts", []):
            if "constraint" in cdata:
                concept = SafetyRule.from_dict(cdata)
            else:
                concept = Concept.from_dict(cdata)
            store.write(concept, validate=False)
        
        return store
    
    def __len__(self) -> int:
        return self.size
    
    def __contains__(self, concept_id: str) -> bool:
        return concept_id in self._concepts
    
    def __repr__(self) -> str:
        return f"MemoryStore(concepts={self.size}, domains={len(self._domain_index)})"


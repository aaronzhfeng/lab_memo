"""
LabMemo Memory Reader

Enhanced retrieval with embedding-based semantic search.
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
class SemanticQuery:
    """Query with semantic search capabilities."""
    
    text: str
    domains: List[str] = field(default_factory=list)
    concept_types: List[ConceptType] = field(default_factory=list)
    
    # Semantic options
    use_embeddings: bool = True
    similarity_threshold: float = 0.5
    
    # Result options
    top_k: int = 5
    rerank: bool = True


class MemoryReader:
    """
    Enhanced memory reader with semantic search.
    
    Features:
    - Embedding-based similarity search
    - Hybrid retrieval (keyword + semantic)
    - Re-ranking for relevance
    - Query expansion
    
    Example:
        reader = MemoryReader(store, embedding_model="all-MiniLM-L6-v2")
        
        results = reader.search("how to identify wave parameters")
        for concept, score in zip(results.concepts, results.scores):
            print(f"{concept.name}: {score:.2f}")
    """
    
    def __init__(
        self,
        memory: MemoryStore,
        embedding_model: Optional[str] = None,
    ):
        """
        Initialize the MemoryReader.
        
        Args:
            memory: MemoryStore to read from
            embedding_model: Optional sentence-transformer model name
        """
        self.memory = memory
        self._embedder = None
        self._embeddings: Dict[str, List[float]] = {}
        
        if embedding_model:
            self._init_embedder(embedding_model)
    
    def _init_embedder(self, model_name: str):
        """Initialize the embedding model."""
        try:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(model_name)
            logger.info(f"Loaded embedding model: {model_name}")
            
            # Pre-compute embeddings for existing concepts
            self._precompute_embeddings()
        except ImportError:
            logger.warning("sentence-transformers not installed. Install with: pip install sentence-transformers")
        except Exception as e:
            logger.warning(f"Failed to load embedding model: {e}")
    
    def _precompute_embeddings(self):
        """Pre-compute embeddings for all concepts in memory."""
        if not self._embedder:
            return
        
        for concept in self.memory.list_all():
            if concept.id not in self._embeddings:
                text = self._concept_to_text(concept)
                self._embeddings[concept.id] = self._embedder.encode(text).tolist()
    
    def _concept_to_text(self, concept: Concept) -> str:
        """Convert concept to text for embedding."""
        parts = [concept.name, concept.description]
        parts.extend(concept.relevance_cues)
        parts.extend(concept.domain_tags)
        return " ".join(parts)
    
    def search(self, query: SemanticQuery) -> RetrievalResult:
        """
        Perform semantic search over the memory store.
        
        Args:
            query: SemanticQuery with search parameters
            
        Returns:
            RetrievalResult with ranked concepts
        """
        import time
        start = time.time()
        
        # Get candidates from keyword search
        base_query = Query(
            text=query.text,
            domains=query.domains if query.domains else None,
            concept_types=query.concept_types if query.concept_types else None,
            limit=query.top_k * 3,  # Get more for reranking
        )
        base_results = self.memory.read(base_query)
        
        # If embeddings available, rerank by semantic similarity
        if query.use_embeddings and self._embedder:
            scored = self._semantic_rerank(query.text, base_results.concepts)
            
            # Filter by threshold
            scored = [(c, s) for c, s in scored if s >= query.similarity_threshold]
            
            # Sort and limit
            scored.sort(key=lambda x: x[1], reverse=True)
            scored = scored[:query.top_k]
            
            concepts = [s[0] for s in scored]
            scores = [s[1] for s in scored]
        else:
            concepts = base_results.concepts[:query.top_k]
            scores = base_results.scores[:query.top_k]
        
        elapsed = (time.time() - start) * 1000
        
        return RetrievalResult(
            concepts=concepts,
            scores=scores,
            query=base_query,
            total_matches=len(concepts),
            retrieval_time_ms=elapsed,
        )
    
    def _semantic_rerank(
        self,
        query_text: str,
        concepts: List[Concept],
    ) -> List[tuple]:
        """Rerank concepts by semantic similarity to query."""
        if not self._embedder:
            return [(c, 0.5) for c in concepts]
        
        # Encode query
        query_emb = self._embedder.encode(query_text)
        
        scored = []
        for concept in concepts:
            # Get or compute concept embedding
            if concept.id not in self._embeddings:
                text = self._concept_to_text(concept)
                self._embeddings[concept.id] = self._embedder.encode(text).tolist()
            
            concept_emb = self._embeddings[concept.id]
            similarity = self._cosine_similarity(query_emb, concept_emb)
            scored.append((concept, similarity))
        
        return scored
    
    def _cosine_similarity(self, a, b) -> float:
        """Compute cosine similarity between vectors."""
        import math
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = math.sqrt(sum(x * x for x in a))
        norm_b = math.sqrt(sum(x * x for x in b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)
    
    def search_similar(
        self,
        concept: Concept,
        top_k: int = 5,
    ) -> List[Concept]:
        """
        Find concepts similar to a given concept.
        
        Args:
            concept: Reference concept
            top_k: Number of similar concepts to return
            
        Returns:
            List of similar concepts
        """
        if not self._embedder:
            # Fall back to cue-based similarity
            query = Query(
                relevance_cues=concept.relevance_cues,
                domains=concept.domain_tags,
                limit=top_k + 1,
            )
            results = self.memory.read(query)
            return [c for c in results.concepts if c.id != concept.id][:top_k]
        
        # Get concept embedding
        if concept.id not in self._embeddings:
            text = self._concept_to_text(concept)
            self._embeddings[concept.id] = self._embedder.encode(text).tolist()
        
        concept_emb = self._embeddings[concept.id]
        
        # Compare with all concepts
        scored = []
        for other in self.memory.list_all():
            if other.id == concept.id:
                continue
            
            if other.id not in self._embeddings:
                text = self._concept_to_text(other)
                self._embeddings[other.id] = self._embedder.encode(text).tolist()
            
            similarity = self._cosine_similarity(concept_emb, self._embeddings[other.id])
            scored.append((other, similarity))
        
        scored.sort(key=lambda x: x[1], reverse=True)
        return [s[0] for s in scored[:top_k]]
    
    def expand_query(self, query: str) -> List[str]:
        """
        Expand query with related terms.
        
        Simple implementation - can be enhanced with WordNet or LLM.
        """
        expansions = [query]
        
        # Simple synonym expansion
        synonyms = {
            "identify": ["detect", "find", "determine"],
            "wave": ["oscillation", "vibration"],
            "speed": ["velocity", "rate"],
            "heat": ["temperature", "thermal", "warm"],
            "safe": ["secure", "protected"],
        }
        
        words = query.lower().split()
        for word in words:
            if word in synonyms:
                for syn in synonyms[word]:
                    expanded = query.lower().replace(word, syn)
                    expansions.append(expanded)
        
        return expansions[:5]  # Limit expansions
    
    def add_embedding(self, concept_id: str):
        """Add embedding for a newly stored concept."""
        if not self._embedder:
            return
        
        concept = self.memory.get(concept_id)
        if concept:
            text = self._concept_to_text(concept)
            self._embeddings[concept_id] = self._embedder.encode(text).tolist()


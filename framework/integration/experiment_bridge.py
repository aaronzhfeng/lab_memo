"""
LabMemo Experiment Bridge

Bridges the LabMemo framework with the experiments/ directory,
enabling concept-level memory for the neural operator experiments.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import logging

from ..core import (
    Concept,
    ConceptType,
    TypedParameter,
    ParameterType,
    MemoryStore,
    Query,
)
from ..architecture import Planner, Selector, Verifier, Plan
from ..safety import load_rules_to_store

logger = logging.getLogger(__name__)


class ExperimentBridge:
    """
    Bridge between LabMemo framework and experiments.
    
    This class provides:
    - Pre-loaded concepts for wave equation experiments
    - Integration with training/evaluation pipelines
    - Concept extraction from experimental results
    
    Example:
        bridge = ExperimentBridge()
        
        # Store a learned concept
        bridge.store_learned_concept(
            name="WaveSpeedMLP",
            description="MLP for wave speed identification",
            performance={"error": 4.01, "accuracy": 0.96},
        )
        
        # Query for relevant concepts
        concepts = bridge.query_concepts("wave speed identification")
    """
    
    def __init__(self, persist_path: Optional[str] = None):
        """
        Initialize the experiment bridge.
        
        Args:
            persist_path: Optional path to persist the memory store
        """
        self.store = MemoryStore(persist_path=persist_path)
        self.planner = Planner(self.store)
        self.selector = Selector(self.store)
        self.verifier = Verifier(self.store)
        
        # Load pre-defined concepts and rules
        self._load_wave_equation_concepts()
        load_rules_to_store(self.store, domains=["physics", "wave"])
        
        logger.info(f"ExperimentBridge initialized with {self.store.size} concepts/rules")
    
    def _load_wave_equation_concepts(self):
        """Load pre-defined concepts for wave equation experiments."""
        
        # L-Concept: Wave Speed Identification
        self.store.write(Concept(
            name="WaveSpeedIdentification",
            concept_type=ConceptType.PROCEDURE,
            inputs=[
                TypedParameter("wave_snapshots", ParameterType.TENSOR,
                              description="Spatiotemporal wave data [batch, time, space]"),
                TypedParameter("spatial_points", ParameterType.INTEGER,
                              description="Number of spatial discretization points"),
                TypedParameter("time_points", ParameterType.INTEGER,
                              description="Number of time steps"),
            ],
            outputs=[
                TypedParameter("wave_speed", ParameterType.FLOAT,
                              description="Identified wave speed parameter c"),
                TypedParameter("uncertainty", ParameterType.FLOAT,
                              description="Prediction uncertainty"),
            ],
            description="Identify wave speed parameter from spatiotemporal observations using neural operator",
            implementation="""
            1. Flatten spatiotemporal input to feature vector
            2. Pass through MLP encoder
            3. Output scalar wave speed prediction
            4. Validate against physical bounds [0.1, 10.0]
            """,
            relevance_cues=["wave equation", "inverse problem", "parameter identification", 
                          "neural operator", "pde"],
            domain_tags=["physics", "pde", "wave"],
            confidence=0.95,
        ))
        
        # L-Forgetting: Sequential Learning with EWC
        self.store.write(Concept(
            name="SequentialLearningEWC",
            concept_type=ConceptType.STRATEGY,
            inputs=[
                TypedParameter("model", ParameterType.ANY,
                              description="Neural network model"),
                TypedParameter("task_sequence", ParameterType.LIST,
                              description="Sequence of tasks to learn"),
                TypedParameter("ewc_lambda", ParameterType.FLOAT,
                              description="EWC regularization strength"),
            ],
            outputs=[
                TypedParameter("trained_model", ParameterType.ANY,
                              description="Model trained on all tasks"),
                TypedParameter("fisher_matrices", ParameterType.LIST,
                              description="Fisher information matrices per task"),
            ],
            description="Sequential learning with Elastic Weight Consolidation to prevent catastrophic forgetting",
            implementation="""
            1. For each task in sequence:
               a. Train on current task
               b. Compute Fisher information matrix
               c. Store optimal parameters
            2. For subsequent tasks, add EWC penalty:
               L_ewc = sum_i (F_i * (theta - theta_i*)^2)
            """,
            relevance_cues=["continual learning", "catastrophic forgetting", "ewc",
                          "sequential", "lifelong learning"],
            domain_tags=["machine learning", "continual learning"],
            confidence=0.87,
        ))
        
        # Data Generation Concept
        self.store.write(Concept(
            name="WaveDataGeneration",
            concept_type=ConceptType.PROCEDURE,
            inputs=[
                TypedParameter("wave_speed_range", ParameterType.LIST,
                              description="[min, max] range for wave speed"),
                TypedParameter("num_samples", ParameterType.INTEGER,
                              description="Number of samples to generate"),
                TypedParameter("spatial_points", ParameterType.INTEGER,
                              description="Spatial grid resolution"),
                TypedParameter("time_points", ParameterType.INTEGER,
                              description="Temporal resolution"),
            ],
            outputs=[
                TypedParameter("wave_data", ParameterType.TENSOR,
                              description="Generated wave snapshots"),
                TypedParameter("wave_speeds", ParameterType.TENSOR,
                              description="Ground truth wave speeds"),
            ],
            description="Generate synthetic wave equation data with analytic solutions",
            implementation="""
            For each sample:
            1. Sample wave speed c ~ Uniform(c_min, c_max)
            2. Set initial condition u(x, 0) = exp(-(x - 0.5)^2 / 0.01)
            3. Compute analytic solution with damping
            4. Sample at discrete time/space points
            """,
            relevance_cues=["wave equation", "data generation", "synthetic data",
                          "analytic solution"],
            domain_tags=["physics", "pde", "data"],
            confidence=1.0,
        ))
        
        # FNO Baseline
        self.store.write(Concept(
            name="FourierNeuralOperator",
            concept_type=ConceptType.PROCEDURE,
            inputs=[
                TypedParameter("input_function", ParameterType.TENSOR,
                              description="Input function discretization"),
                TypedParameter("num_modes", ParameterType.INTEGER,
                              description="Number of Fourier modes"),
                TypedParameter("hidden_dim", ParameterType.INTEGER,
                              description="Hidden layer dimension"),
            ],
            outputs=[
                TypedParameter("output_function", ParameterType.TENSOR,
                              description="Output function prediction"),
            ],
            description="Fourier Neural Operator for learning mappings between function spaces",
            implementation="""
            1. Lift input to higher dimension
            2. Apply spectral convolution layers:
               - FFT -> filter in frequency domain -> iFFT
            3. Project to output dimension
            """,
            relevance_cues=["fno", "fourier", "neural operator", "spectral"],
            domain_tags=["machine learning", "pde", "neural operator"],
            confidence=0.9,
        ))
    
    def store_learned_concept(
        self,
        name: str,
        description: str,
        performance: Dict[str, float],
        inputs: Optional[List[Dict]] = None,
        outputs: Optional[List[Dict]] = None,
        source_experiment: Optional[str] = None,
    ) -> str:
        """
        Store a concept learned from an experiment.
        
        Args:
            name: Concept name
            description: What the concept does
            performance: Performance metrics (e.g., {"error": 4.01, "accuracy": 0.96})
            inputs: Input parameter specifications
            outputs: Output parameter specifications
            source_experiment: Name of the experiment that produced this
            
        Returns:
            Concept ID
        """
        # Convert performance to confidence
        accuracy = performance.get("accuracy", 1.0 - performance.get("error", 0) / 100)
        confidence = min(1.0, max(0.0, accuracy))
        
        # Create typed parameters
        typed_inputs = []
        if inputs:
            for inp in inputs:
                typed_inputs.append(TypedParameter(
                    name=inp.get("name", "input"),
                    param_type=inp.get("type", ParameterType.ANY),
                    description=inp.get("description", ""),
                ))
        
        typed_outputs = []
        if outputs:
            for out in outputs:
                typed_outputs.append(TypedParameter(
                    name=out.get("name", "output"),
                    param_type=out.get("type", ParameterType.ANY),
                    description=out.get("description", ""),
                ))
        
        concept = Concept(
            name=name,
            concept_type=ConceptType.PROCEDURE,
            inputs=typed_inputs,
            outputs=typed_outputs,
            description=description,
            confidence=confidence,
            source_experiment=source_experiment,
            relevance_cues=name.lower().split("_") + description.lower().split()[:5],
            domain_tags=["learned", "experiment"],
        )
        
        return self.store.write(concept)
    
    def query_concepts(
        self,
        query_text: str,
        domain: Optional[str] = None,
        top_k: int = 5,
    ) -> List[Concept]:
        """
        Query for relevant concepts.
        
        Args:
            query_text: Natural language query
            domain: Optional domain filter
            top_k: Number of results to return
            
        Returns:
            List of matching concepts
        """
        from ..architecture import SelectionCriteria
        
        criteria = SelectionCriteria(
            query_text=query_text,
            domains=[domain] if domain else [],
            top_k=top_k,
        )
        
        result = self.selector.select(criteria)
        return result.concepts
    
    def create_experiment_plan(
        self,
        goal: str,
        available_data: Dict[str, Any],
    ) -> Plan:
        """
        Create a plan for an experiment.
        
        Args:
            goal: What the experiment should achieve
            available_data: Available input data
            
        Returns:
            Experiment plan
        """
        plan = self.planner.create_plan(goal, domain="physics")
        
        # Bind available data to plan context
        plan.context.update(available_data)
        
        return plan
    
    def verify_experiment(
        self,
        parameters: Dict[str, Any],
    ) -> Tuple[bool, List[str]]:
        """
        Verify experiment parameters are safe.
        
        Args:
            parameters: Experiment parameters to verify
            
        Returns:
            (is_safe, list of violation messages)
        """
        result = self.verifier.verify_action("experiment", parameters)
        
        messages = [str(v) for v in result.violations]
        return result.is_safe, messages
    
    def get_experiment_summary(self) -> Dict:
        """Get summary of stored concepts and rules."""
        return {
            "total_concepts": self.store.size,
            "procedures": len(self.store.get_by_type(ConceptType.PROCEDURE)),
            "strategies": len(self.store.get_by_type(ConceptType.STRATEGY)),
            "safety_rules": len(self.store.get_by_type(ConceptType.PRECAUTION)),
            "domains": self.store.list_domains(),
        }


def integrate_with_training(bridge: ExperimentBridge, config: Dict) -> Dict:
    """
    Helper function to integrate LabMemo with training pipelines.
    
    Args:
        bridge: ExperimentBridge instance
        config: Training configuration
        
    Returns:
        Updated config with LabMemo integration
    """
    # Verify training parameters
    is_safe, violations = bridge.verify_experiment(config)
    
    if not is_safe:
        logger.warning(f"Training config has safety concerns: {violations}")
    
    # Query for relevant concepts
    if "task" in config:
        concepts = bridge.query_concepts(config["task"])
        config["relevant_concepts"] = [c.name for c in concepts]
    
    return config


def extract_concept_from_results(
    bridge: ExperimentBridge,
    experiment_name: str,
    results: Dict,
) -> str:
    """
    Extract and store a concept from experimental results.
    
    Args:
        bridge: ExperimentBridge instance
        experiment_name: Name of the experiment
        results: Experiment results dictionary
        
        Returns:
        Stored concept ID
    """
    # Extract performance metrics
    performance = {}
    for key in ["accuracy", "error", "loss", "mse"]:
        if key in results:
            performance[key] = results[key]
    
    # Create description from results
    description = f"Learned from {experiment_name}. "
    if "accuracy" in performance:
        description += f"Achieved {performance['accuracy']:.2%} accuracy. "
    if "error" in performance:
        description += f"Mean error: {performance['error']:.2f}%. "
    
    return bridge.store_learned_concept(
        name=experiment_name,
        description=description,
        performance=performance,
        source_experiment=experiment_name,
    )


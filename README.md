# LabMemo: Concept-Level Memory for Autonomous Scientific Discovery

[![Paper](https://img.shields.io/badge/Paper-PDF-red)](paper/LabMemo_Paper.pdf)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org/)

This repository contains the experimental validation code for **LabMemo**, a concept-level memory framework for autonomous scientific workflows.

## Overview

LabMemo introduces a Program Synthesis (PS)-style abstraction for memory in autonomous scientific agents. Key contributions:

- **Concept-level memory** that stores reusable, modular knowledge distilled from experimental experience
- **Compositional generalization** through parameterized, typed concept interfaces
- **Catastrophic forgetting prevention** via additive memory mechanisms

We validate these principles through neural operator experiments on wave equation learning tasks.

## Key Results

| Experiment | Metric | Result | Target |
|------------|--------|--------|--------|
| L-Concept | Parameter ID Error | **1.78%** | < 5% ✓ |
| L-Forgetting | Task Retention (EWC) | **99%** | ≥ 85% ✓ |
| L-Forgetting | Forgetting Rate | **0.5%** | < 5% ✓ |

## Repository Structure

```
lab_memo/
├── paper/                      # Published paper
│   └── LabMemo_Paper.pdf
├── experiments/                # Proof-of-concept validation
│   ├── src/                    # Neural operator modules
│   │   ├── data/               # Wave equation data generation
│   │   ├── models/             # MLP, FNO, Physics-MLP
│   │   ├── training/           # Trainer, EWC implementation
│   │   └── utils/              # Metrics, logging, seeding
│   ├── scripts/                # Experiment runners
│   ├── configs/                # Hyperparameter configs
│   └── figures/                # Generated figures
├── framework/                  # LabMemo Framework (Planner-Selector-Verifier)
│   ├── core/                   # Concept schemas, types, memory store
│   ├── architecture/           # Planner, Selector, Verifier, LLM
│   ├── operations/             # MemoryWriter, MemoryReader
│   ├── safety/                 # 19 safety rules, digital twin
│   └── integration/            # Bridge to experiments
├── examples/                   # Demo scripts
└── tests/                      # Integration tests
```

## Quick Start

### Installation

```bash
git clone https://github.com/YOUR_USERNAME/lab_memo.git
cd lab_memo/experiments
pip install -r requirements.txt
```

### Run All Experiments

```bash
cd experiments
python scripts/run_all.py
```

This runs:
1. **L-Concept**: Wave speed parameter identification from 50 samples
2. **L-Forgetting**: Sequential learning with EWC vs baseline
3. **Ablations**: FNO and physics-informed feature comparisons

### Run Individual Experiments

```bash
# L-Concept experiment
python scripts/run_l_concept.py

# L-Forgetting experiment  
python scripts/run_l_forgetting.py

# Ablation studies
python scripts/run_ablations.py
```

### Generate Figures

```bash
python scripts/plot_paper_figures.py
python scripts/plot_extended_analysis.py
```

## Framework

The `framework/` folder contains the full **Planner-Selector-Verifier** architecture described in the paper.

### Quick Start

```python
from framework import (
    MemoryStore, Concept, ConceptType,
    Planner, Selector, Verifier,
)

# Create memory and components
store = MemoryStore()
planner = Planner(store)
verifier = Verifier(store)

# Store a concept
concept = Concept(
    name="WaveSpeedIdentification",
    concept_type=ConceptType.PROCEDURE,
    description="Identify wave speed from spatiotemporal data",
)
store.write(concept)

# Create and verify a plan
plan = planner.create_plan("Identify wave speed from measurements")
result = verifier.verify_plan(plan)
print(f"Safe to execute: {result.is_safe}")
```

### Features

| Component | Description |
|-----------|-------------|
| **MemoryStore** | Additive concept storage with indexing |
| **Planner** | Goal → Plan decomposition |
| **Selector** | Multi-criteria concept retrieval |
| **Verifier** | Safety + type verification |
| **MemoryWriter** | Auto-distill experiments → concepts |
| **DigitalTwin** | Simulate plans before execution |
| **19 Safety Rules** | Chemistry, physics, robotics, wave equations |

### End-to-End Demo

```bash
python examples/demo.py
```

## Experiments

### L-Concept: Learning from Limited Data

Validates that concept-level abstraction enables sample-efficient learning. A neural operator learns the wave speed parameter from only 50 training samples.

**Task**: Inverse problem - infer wave speed `c` from spatiotemporal observations of:

$$\frac{\partial^2 u}{\partial t^2} = c^2 \frac{\partial^2 u}{\partial x^2}$$

### L-Forgetting: Preventing Catastrophic Forgetting

Validates that additive memory mechanisms prevent knowledge loss during sequential learning. Uses Elastic Weight Consolidation (EWC) as a neural analog to LabMemo's external concept store.

**Tasks**: Sequential training on wave dynamics with varying damping coefficients (γ = 0.1, 0.3, 0.6)

### Ablation Studies

Compares architectural approaches:
- **MLP** (baseline): Simple feedforward network
- **FNO**: Fourier Neural Operator for spectral methods
- **Physics-MLP**: Hand-crafted physics-informed features

## Configuration

Edit `configs/default.yaml` to customize:

```yaml
l_concept:
  n_train: 50
  c_range: [1.0, 5.0]
  epochs: 200

l_forgetting:
  ewc_lambda: 1000
  tasks: [0.1, 0.3, 0.6]

model:
  hidden_dims: [128, 64, 32]
```

## Requirements

- Python 3.8+
- PyTorch 2.0+
- NumPy, SciPy, Matplotlib
- CUDA GPU (recommended)

## Publication

**Accepted** at the **IROS 2025 Workshop on Embodied AI and Robotics for Future Scientific Discovery (AIR4S)**.

## License

MIT License

## Authors

- Zhaoxiang Feng
- David Scott Lewis  
- Enrique Zueco

**AI Executive Consulting (AIXC)**, Zaragoza, Spain

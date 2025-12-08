# 03 - Experiments Implementation

## Overview

The `experiments/` folder contains code to reproduce the paper's neural operator experiments. This document explains what has been implemented and how to use/extend it.

## Architecture

```
experiments/
├── configs/default.yaml     # All hyperparameters
├── src/
│   ├── data/               # Data generation & loading
│   ├── models/             # Neural network architectures
│   ├── training/           # Training loops & EWC
│   └── utils/              # Helpers (seed, metrics)
└── scripts/                # Executable experiments
```

## Implemented Components

### ✅ Data Generation (`src/data/wave_equation.py`)

**Purpose**: Generate synthetic wave equation data using analytic solutions (no numerical PDE solver needed).

**Key Class**: `WaveEquationGenerator`

```python
from src.data.wave_equation import WaveEquationGenerator

gen = WaveEquationGenerator(nx=128, nt=20, t_max=1.0)

# Single sample
U = gen.generate_sample(c=2.0, gamma=0.0)  # Shape: (20, 128)

# Dataset
X, y = gen.generate_dataset(
    n_samples=50,
    c_range=(1.0, 5.0),
    gamma=0.0,
    normalize=True
)
```

**Math**: Uses analytic solution for 1D damped wave equation:
```
u(x,t) = e^(-γt) sin(πx) cos(ωt)
where ω = √(c²π² - γ²)
```

### ✅ Datasets (`src/data/datasets.py`)

**Classes**:
- `LConceptDataset` - Regression (predicting wave speed c)
- `LForgettingDataset` - Classification (c discretized into 5 classes)

**Helper Function**:
```python
from src.data.datasets import create_data_loaders

loaders = create_data_loaders(
    X_train, y_train,
    X_test, y_test,
    batch_size=16,
    val_split=0.2,
    classification=False  # True for L-Forgetting
)
```

### ✅ MLP Model (`src/models/mlp.py`)

**Purpose**: Neural operator for wave speed identification.

**Architecture** (from config):
```
Input: 2560 (128 × 20 flattened grid)
  → Linear(2560, 1024) + ReLU
  → Linear(1024, 512) + ReLU
  → Linear(512, 256) + ReLU
  → Linear(256, 1)      # Regression
  → Linear(256, 5)      # Classification (L-Forgetting)
```

**Usage**:
```python
from src.models.mlp import MLPRegressor, MLPClassifier

# For L-Concept
model = MLPRegressor(input_dim=2560, hidden_dims=[1024, 512, 256])

# For L-Forgetting
model = MLPClassifier(input_dim=2560, n_classes=5, hidden_dims=[1024, 512, 256])
```

### ✅ Trainer (`src/training/trainer.py`)

**Purpose**: Generic training loop supporting both regression and classification.

**Features**:
- Train/validation split
- Early stopping
- EWC regularization support
- Metric tracking

**Usage**:
```python
from src.training.trainer import Trainer

trainer = Trainer(model, optimizer, criterion, device='mps')

history = trainer.fit(
    train_loader,
    val_loader,
    epochs=500,
    ewc_lambda=0.0,  # Set > 0 for EWC
    early_stopping_patience=50
)

results = trainer.evaluate(test_loader, return_predictions=True)
```

### ✅ EWC (`src/training/ewc.py`)

**Purpose**: Elastic Weight Consolidation for preventing catastrophic forgetting.

**Implementation**: Follows Kirkpatrick et al. (2017)
- Computes diagonal Fisher information matrix
- Accumulates Fisher across tasks (additive memory)
- Penalizes changes to important parameters

**Usage**:
```python
from src.training.ewc import EWC

ewc = EWC(model, device='mps')

# After training on Task A:
ewc.consolidate(task_a_loader)

# Training on Task B with EWC:
for x, y in task_b_loader:
    loss = criterion(model(x), y)
    loss += lambda_ewc * ewc.penalty(model)
    loss.backward()
```

### ✅ Utilities (`src/utils/`)

**Seed Management** (`seed.py`):
```python
from src.utils.seed import set_seed, get_device

set_seed(42)
device = get_device()  # Returns 'cuda', 'mps', or 'cpu'
```

**Metrics** (`metrics.py`):
```python
from src.utils.metrics import compute_regression_metrics, compute_forgetting

metrics = compute_regression_metrics(predictions, targets)
# Returns: mse, rmse, mean_rel_error_pct, std_rel_error_pct

forgetting = compute_forgetting(acc_before=0.90, acc_after=0.85)
# Returns: 0.05
```

### ✅ L-Concept Script (`scripts/run_l_concept.py`)

**Complete experiment** that:
1. Generates train/test data
2. Trains MLP regressor
3. Evaluates on interpolation and extrapolation sets
4. Reports metrics and saves results

**Run**:
```bash
cd experiments
python scripts/run_l_concept.py
```

**Expected Output**:
```
Interpolation (c ∈ [1.0, 5.0]):
  Mean Relative Error: ~4% ± ~7%
  Target: < 5%  →  ✓ PASS

Low Extrapolation (c ∈ [0.2, 1.0]):
  Mean Relative Error: ~100%+

High Extrapolation (c ∈ [5.0, 8.0]):
  Mean Relative Error: ~20-30%
```

## Configuration

All hyperparameters are in `configs/default.yaml`:

```yaml
seed: 42

data:
  nx: 128          # Spatial grid points
  nt: 20           # Time steps
  c_train: [1.0, 5.0]

l_concept:
  n_train: 50
  model:
    hidden_dims: [1024, 512, 256]
  training:
    epochs: 500
    lr: 0.001
    batch_size: 16

l_forgetting:
  tasks:
    A: 0.1         # γ values
    B: 0.3
    C: 0.6
  ewc:
    lambda: 100.0
```

## What Still Needs Implementation

| Component | File | Status | Notes |
|-----------|------|--------|-------|
| L-Forgetting script | `scripts/run_l_forgetting.py` | ❌ TODO | Sequential training + EWC comparison |
| Ablation script | `scripts/run_ablations.py` | ❌ TODO | FNO + Physics-informed |
| FNO model | `src/models/fno.py` | ❌ TODO | Fourier Neural Operator |
| Physics MLP | `src/models/physics_mlp.py` | ❌ TODO | Hand-crafted features |
| Plotting | `src/utils/plotting.py` | ❌ TODO | Generate paper figures |
| Notebooks | `notebooks/*.ipynb` | ❌ TODO | Interactive analysis |

See `04_continuation_guide.md` for implementation instructions.


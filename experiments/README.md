# LabMemo Experiments

Reproducibility implementation for the LabMemo paper's neural operator experiments.

**Status**: ✅ Complete - All experiments implemented with comprehensive logging.

## Project Structure

```
experiments/
├── README.md                 # This file
├── requirements.txt          # Python dependencies
├── configs/
│   └── default.yaml          # All hyperparameters
│
├── src/
│   ├── data/
│   │   ├── wave_equation.py  # ✅ Analytic PDE solution generator
│   │   └── datasets.py       # ✅ PyTorch datasets
│   │
│   ├── models/
│   │   ├── mlp.py            # ✅ MLP neural operator
│   │   ├── fno.py            # ✅ Fourier Neural Operator (ablation)
│   │   └── physics_mlp.py    # ✅ Physics-informed features + MLP (ablation)
│   │
│   ├── training/
│   │   ├── trainer.py        # ✅ Generic training loop
│   │   └── ewc.py            # ✅ Elastic Weight Consolidation
│   │
│   └── utils/
│       ├── metrics.py        # ✅ Evaluation metrics
│       ├── seed.py           # ✅ Reproducibility helpers
│       └── logging.py        # ✅ Comprehensive experiment logging
│
├── scripts/
│   ├── run_l_concept.py      # ✅ L-Concept experiment
│   ├── run_l_forgetting.py   # ✅ L-Forgetting experiment
│   ├── run_ablations.py      # ✅ FNO + Physics-informed ablations
│   └── run_all.py            # ✅ Run complete pipeline
│
└── results/                  # Experiment outputs (auto-generated)
    ├── l_concept/
    │   └── <timestamp>/      # Timestamped run directory
    ├── l_forgetting/
    │   └── <timestamp>/
    └── ablations/
        └── <timestamp>/
```

## Quick Start

```bash
# 1. Create environment
conda create -n labmemo python=3.10
conda activate labmemo
pip install -r requirements.txt

# 2. Run all experiments
python scripts/run_all.py

# Or run individually:
python scripts/run_l_concept.py      # ~1-2 min
python scripts/run_l_forgetting.py   # ~5-10 min
python scripts/run_ablations.py      # ~5-10 min
```

## Experiments Overview

### 1. L-Concept (Wave Speed Identification)
- **Goal**: Learn wave speed `c` from 50 training samples
- **Target**: < 5% interpolation error
- **Model**: MLP (2560 → 1024 → 512 → 256 → 1)

### 2. L-Forgetting (Catastrophic Forgetting Prevention)
- **Goal**: Maintain accuracy across sequential tasks
- **Target**: ≥ 85% average accuracy, < 5% forgetting
- **Method**: EWC vs Baseline comparison
- **Tasks**: 3 damping coefficients (γ = 0.1, 0.3, 0.6)

### 3. Ablations
- **FNO**: Show complex architecture underperforms
- **Physics-informed**: Show hand-crafted features underperform

## Key Parameters

| Parameter | Value |
|-----------|-------|
| Spatial grid (Nx) | 128 |
| Time steps (Nt) | 20 |
| Wave speed range | [1.0, 5.0] |
| L-Concept train samples | 50 |
| L-Forgetting train/task | 1000 |
| EWC lambda | 100 |

## Expected Results

| Experiment | Metric | Target | Paper |
|------------|--------|--------|-------|
| L-Concept | Interp Error | < 5% | 4.01% |
| L-Forgetting (EWC) | Avg Accuracy | ≥ 85% | 87% |
| L-Forgetting (EWC) | Forgetting | < 5% | 0.1% |

## Comprehensive Logging

Each experiment run saves comprehensive results for later analysis:

### Output Directory Structure

```
results/<experiment>/<timestamp>/
├── summary.json           # Human-readable results summary
├── config.yaml            # Configuration snapshot used
├── experiment.log         # Timestamped log messages
├── results.npz            # Flat metrics (backward compatible)
│
├── training_history.json  # Training loss curves (readable)
├── training_history.npz   # Training loss curves (numpy)
│
├── checkpoints/
│   └── best_model.pt      # Model weights & optimizer state
│
└── predictions/
    ├── interp_predictions.npz      # Interpolation predictions & targets
    ├── extrap_low_predictions.npz  # Low extrapolation predictions
    └── extrap_high_predictions.npz # High extrapolation predictions
```

### What Gets Saved

| Category | Contents |
|----------|----------|
| **Config** | Complete hyperparameters used for the run |
| **Training History** | Epoch-by-epoch train/val loss curves |
| **Model Checkpoints** | Best model weights, optimizer state, epoch number |
| **Predictions** | Raw model outputs + ground truth for all splits |
| **Metrics** | All computed metrics (errors, accuracies, etc.) |
| **Metadata** | Start/end times, duration, experiment status |

### Loading Results

```python
from src.utils.logging import load_experiment, get_latest_experiment

# Load specific run
results = load_experiment('results/l_concept/20241208_143022')

# Load latest run
latest_dir = get_latest_experiment('l_concept')
results = load_experiment(latest_dir)

# Access data
print(results['summary'])           # Summary with all metrics
print(results['config'])            # Config used
print(results['histories'])         # Training curves
print(results['predictions'])       # Raw predictions

# Load predictions for plotting
import numpy as np
preds = np.load('results/l_concept/latest/predictions/interp_predictions.npz')
print(preds['predictions'], preds['targets'])
```

### Symlink to Latest Run

Each experiment creates a `latest` symlink pointing to the most recent run:

```bash
# These are equivalent:
results/l_concept/latest/
results/l_concept/20241208_143022/  # Actual timestamped directory
```

## Generating Figures

With comprehensive logging, you can generate paper figures:

```python
import json
import numpy as np
import matplotlib.pyplot as plt

# Load training history
with open('results/l_concept/latest/training_history.json') as f:
    history = json.load(f)

# Plot loss curves
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history['train_loss'], label='Train')
plt.plot(history['val_loss'], label='Val')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.title('L-Concept Training')

# Load predictions and plot
preds = np.load('results/l_concept/latest/predictions/interp_predictions.npz')
plt.subplot(1, 2, 2)
plt.scatter(preds['targets'], preds['predictions'], alpha=0.5)
plt.plot([1, 5], [1, 5], 'r--', label='Perfect')
plt.xlabel('True Wave Speed')
plt.ylabel('Predicted Wave Speed')
plt.title('Interpolation Results')
plt.savefig('l_concept_results.png')
```

## Notes

1. **Timestamped Runs**: Each experiment run creates a new timestamped directory, preserving all previous runs
2. **Device Detection**: Automatically uses MPS (Mac), CUDA (NVIDIA), or CPU
3. **Reproducibility**: All experiments use seed=42 from config
4. **Modular Design**: Each component can be used independently
5. **Backward Compatible**: `results.npz` maintains flat format for simple loading

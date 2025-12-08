# LabMemo Experiments

Reproducibility implementation for the LabMemo paper's neural operator experiments.

**Status**: ✅ Complete - All experiments implemented and ready to run.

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
│       └── seed.py           # ✅ Reproducibility helpers
│
├── scripts/
│   ├── run_l_concept.py      # ✅ L-Concept experiment
│   ├── run_l_forgetting.py   # ✅ L-Forgetting experiment
│   ├── run_ablations.py      # ✅ FNO + Physics-informed ablations
│   └── run_all.py            # ✅ Run complete pipeline
│
├── results/                  # Experiment outputs (auto-generated)
│   ├── l_concept/
│   ├── l_forgetting/
│   └── ablations/
│
└── figures/                  # For paper figures (optional)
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


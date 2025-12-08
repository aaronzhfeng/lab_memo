# 06 - Implementation Complete

## Session: December 8, 2025 (continued)

All experiment code has been implemented. This document summarizes the final state.

---

## Completed Components

### 1. L-Concept Experiment ✅
**File**: `scripts/run_l_concept.py`

Trains MLP to identify wave speed from 50 samples.

```bash
cd experiments
python scripts/run_l_concept.py
```

**Expected output**:
- Interpolation error: ~4% (target: < 5%)
- Extrapolation error: ~20-100% (expected to fail)

---

### 2. L-Forgetting Experiment ✅
**File**: `scripts/run_l_forgetting.py`

Sequential training on 3 tasks comparing Baseline vs EWC.

```bash
python scripts/run_l_forgetting.py
```

**Tasks**:
| Task | Damping (γ) | Samples |
|------|-------------|---------|
| A | 0.1 | 1000 train, 200 test |
| B | 0.3 | 1000 train, 200 test |
| C | 0.6 | 1000 train, 200 test |

**Expected output**:
- Baseline: ~86.8% avg accuracy, visible forgetting on Task A
- EWC: ~87% avg accuracy, < 5% forgetting

---

### 3. FNO Ablation ✅
**Files**: 
- `src/models/fno.py` - Fourier Neural Operator implementation
- `scripts/run_ablations.py` - Runs both ablations

**Architecture**:
```
SpectralConv2d layers (4x)
├── 2D FFT → truncate modes → multiply weights → IFFT
├── Bypass convolution (residual)
└── GELU activation

Output: Global pool → FC → scalar
```

**Expected**: ~28% error (significantly worse than MLP)

---

### 4. Physics-Informed Ablation ✅
**Files**:
- `src/models/physics_mlp.py` - Feature extraction + small MLP

**Features extracted**:
1. `A_max` - Maximum amplitude
2. `energy` - Mean of u² + (du/dx)²
3. `dom_freq` - Dominant spatial frequency (FFT)
4. `slope` - Damping estimate from log decay

**Model**: 4 → 32 → 16 → 1

**Expected**: ~28% error (significantly worse than MLP)

---

### 5. Full Pipeline ✅
**File**: `scripts/run_all.py`

```bash
# Run everything
python scripts/run_all.py

# Skip specific experiments
python scripts/run_all.py --skip-ablations
python scripts/run_all.py --skip-l-forgetting
```

---

## File Summary

```
experiments/
├── configs/
│   └── default.yaml           # All hyperparameters
│
├── src/
│   ├── data/
│   │   ├── wave_equation.py   # ✅ PDE generator
│   │   └── datasets.py        # ✅ PyTorch datasets
│   │
│   ├── models/
│   │   ├── mlp.py             # ✅ MLP neural operator
│   │   ├── fno.py             # ✅ Fourier Neural Operator
│   │   └── physics_mlp.py     # ✅ Physics features + MLP
│   │
│   ├── training/
│   │   ├── trainer.py         # ✅ Training loop
│   │   └── ewc.py             # ✅ Elastic Weight Consolidation
│   │
│   └── utils/
│       ├── seed.py            # ✅ Reproducibility
│       └── metrics.py         # ✅ Evaluation metrics
│
└── scripts/
    ├── run_l_concept.py       # ✅ L-Concept experiment
    ├── run_l_forgetting.py    # ✅ L-Forgetting experiment
    ├── run_ablations.py       # ✅ FNO + Physics ablations
    └── run_all.py             # ✅ Full pipeline
```

---

## Running the Experiments

### Prerequisites
```bash
cd experiments
conda activate labmemo  # or create new env
pip install -r requirements.txt
```

### Individual Experiments
```bash
# L-Concept only (~1-2 min)
python scripts/run_l_concept.py

# L-Forgetting only (~5-10 min)
python scripts/run_l_forgetting.py

# Ablations only (~5-10 min)
python scripts/run_ablations.py
```

### Full Pipeline
```bash
# All experiments (~15-20 min)
python scripts/run_all.py
```

---

## Expected Results Summary

| Experiment | Metric | Target | Expected |
|------------|--------|--------|----------|
| L-Concept | Interp Error | < 5% | ~4.01% |
| L-Concept | Extrap Error | High | ~20-100% |
| L-Forgetting (Baseline) | Avg Accuracy | - | ~86.8% |
| L-Forgetting (EWC) | Avg Accuracy | ≥ 85% | ~87% |
| L-Forgetting (EWC) | Forgetting | < 5% | ~0.1% |
| FNO Ablation | Error | >> MLP | ~28% |
| Physics Ablation | Error | >> MLP | ~28% |

---

## Output Files

After running, results are saved to:

```
experiments/results/
├── l_concept/
│   └── results.npz
├── l_forgetting/
│   └── results.npz
└── ablations/
    └── results.npz
```

Load results:
```python
import numpy as np
data = np.load('results/l_concept/results.npz')
print(data['interp_mean_rel_error_pct'])
```

---

## Notes

1. **No training auto-run**: Per project rules, commands are provided for user to execute
2. **Device detection**: Automatically uses MPS (Mac), CUDA (NVIDIA), or CPU
3. **Reproducibility**: All experiments use seed=42 from config
4. **Modular design**: Each component can be used independently

---

## What Remains (Optional)

| Task | Status | Notes |
|------|--------|-------|
| Plotting utilities | Optional | For paper figures |
| Jupyter notebooks | Optional | Interactive analysis |
| Multiple seeds | Optional | For error bars |
| Real figures for paper | Optional | After experiments run |


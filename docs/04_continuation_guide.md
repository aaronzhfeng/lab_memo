# 04 - Continuation Guide

## For Future Implementers

This document provides step-by-step instructions for completing the remaining implementation.

## Prerequisites

```bash
# Setup environment
cd experiments
conda create -n labmemo python=3.10
conda activate labmemo
pip install -r requirements.txt

# Verify L-Concept works
python scripts/run_l_concept.py
```

## Task 1: Implement L-Forgetting Experiment

**File**: `scripts/run_l_forgetting.py`

**Purpose**: Sequential learning on 3 tasks with different damping coefficients, comparing baseline vs EWC.

### Implementation Steps

1. **Generate task datasets**:
```python
from src.data.wave_equation import WaveEquationGenerator
from src.data.datasets import LForgettingDataset

gen = WaveEquationGenerator(nx=128, nt=20)

# Task A: γ = 0.1
X_A, y_A = gen.generate_dataset(n_samples=1000, c_range=(1.0, 5.0), gamma=0.1)

# Task B: γ = 0.3
X_B, y_B = gen.generate_dataset(n_samples=1000, c_range=(1.0, 5.0), gamma=0.3)

# Task C: γ = 0.6
X_C, y_C = gen.generate_dataset(n_samples=1000, c_range=(1.0, 5.0), gamma=0.6)

# Create classification datasets
class_boundaries = [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
dataset_A = LForgettingDataset(X_A, y_A, class_boundaries)
```

2. **Baseline training** (no EWC):
```python
from src.models.mlp import MLPClassifier
from src.training.trainer import Trainer

model = MLPClassifier(input_dim=2560, n_classes=5)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = torch.nn.CrossEntropyLoss()
trainer = Trainer(model, optimizer, criterion, device)

# Train A → B → C sequentially
for task_loader in [loader_A, loader_B, loader_C]:
    trainer.fit(task_loader, epochs=30)
    # Evaluate on all tasks after each
```

3. **EWC training**:
```python
from src.training.ewc import EWC

ewc = EWC(model, device)

# After Task A
trainer.fit(loader_A, epochs=30)
ewc.consolidate(loader_A)
acc_A_before = evaluate(loader_A_test)

# Task B with EWC
trainer.fit(loader_B, epochs=30, ewc_lambda=100.0)
ewc.consolidate(loader_B)

# Task C with EWC
trainer.fit(loader_C, epochs=30, ewc_lambda=100.0)

# Final evaluation
acc_A_after = evaluate(loader_A_test)
forgetting = acc_A_before - acc_A_after
```

4. **Expected results**:
   - Baseline: ~86.8% avg accuracy, Task A drops to ~79.6%
   - EWC: ~87% avg accuracy, ~0.1% forgetting on Task A

---

## Task 2: Implement FNO Ablation

**File**: `src/models/fno.py`

**Purpose**: Show that complex architecture underperforms simple MLP.

### Implementation Steps

1. **Create FNO model**:
```python
import torch
import torch.nn as nn
import torch.fft as fft

class SpectralConv2d(nn.Module):
    """Fourier layer for 2D inputs."""
    def __init__(self, in_channels, out_channels, modes_t, modes_x):
        super().__init__()
        self.modes_t = modes_t
        self.modes_x = modes_x
        
        # Complex weights for Fourier space
        scale = 1 / (in_channels * out_channels)
        self.weights = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes_t, modes_x, dtype=torch.cfloat)
        )
    
    def forward(self, x):
        # x: (batch, channels, t, x)
        x_ft = fft.rfft2(x)
        
        # Multiply in Fourier space (truncated modes)
        out_ft = torch.zeros_like(x_ft)
        out_ft[:, :, :self.modes_t, :self.modes_x] = torch.einsum(
            "bcti,coti->boti",
            x_ft[:, :, :self.modes_t, :self.modes_x],
            self.weights
        )
        
        return fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))

class FNO2d(nn.Module):
    def __init__(self, modes_t=12, modes_x=12, hidden_channels=32, n_layers=4):
        super().__init__()
        self.lift = nn.Linear(1, hidden_channels)
        
        self.layers = nn.ModuleList([
            SpectralConv2d(hidden_channels, hidden_channels, modes_t, modes_x)
            for _ in range(n_layers)
        ])
        
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x):
        # x: (batch, t*x) → reshape to (batch, 1, t, x)
        batch = x.shape[0]
        x = x.view(batch, 20, 128).unsqueeze(1)  # (B, 1, 20, 128)
        
        # Lift to hidden dim
        x = x.permute(0, 2, 3, 1)  # (B, 20, 128, 1)
        x = self.lift(x)
        x = x.permute(0, 3, 1, 2)  # (B, C, 20, 128)
        
        # Fourier layers
        for layer in self.layers:
            x = x + layer(x)
            x = torch.relu(x)
        
        return self.proj(x)
```

2. **Run ablation** in `scripts/run_ablations.py`:
   - Train FNO on same L-Concept data
   - Expected: ~28% error (vs MLP's ~4%)

---

## Task 3: Implement Physics-Informed Features Ablation

**File**: `src/models/physics_mlp.py`

### Implementation Steps

1. **Feature extraction**:
```python
import numpy as np
from scipy.fft import fft

def extract_physics_features(U):
    """
    Extract hand-crafted physics features from wave field.
    
    Args:
        U: Wave field of shape (nt, nx)
    
    Returns:
        features: Array of shape (4,)
    """
    # 1. Max amplitude
    A_max = np.abs(U).max()
    
    # 2. Energy proxy
    du_dx = np.diff(U, axis=1) / (1.0 / 127)
    energy = np.mean(U[:, :-1]**2 + du_dx**2)
    
    # 3. Dominant frequency (at final time)
    spectrum = np.abs(fft(U[-1, :]))
    dom_freq = np.argmax(spectrum[1:len(spectrum)//2]) + 1
    
    # 4. Damping estimate (log decay at center)
    center = U[:, 64]
    t = np.linspace(0, 1, len(center))
    # Fit log|u| vs t
    log_u = np.log(np.abs(center) + 1e-8)
    slope = np.polyfit(t, log_u, 1)[0]
    
    return np.array([A_max, energy, dom_freq, slope])
```

2. **Small MLP**:
```python
class PhysicsInformedMLP(nn.Module):
    def __init__(self, feature_dim=4, hidden_dims=[32, 16]):
        super().__init__()
        layers = []
        prev = feature_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev, h), nn.ReLU()])
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.net(x)
```

3. **Expected result**: ~28% error (matches FNO failure)

---

## Task 4: Generate Paper Figures

**File**: `src/utils/plotting.py`

### Figure 1: L-Concept Results

```python
import matplotlib.pyplot as plt

def plot_l_concept_results(results):
    fig, axes = plt.subplots(1, 4, figsize=(14, 3))
    
    # (a) Parameter ID accuracy
    axes[0].bar(['Interpolation'], [results['interp_error']])
    axes[0].axhline(5, color='r', linestyle='--', label='Target')
    axes[0].set_ylabel('Error (%)')
    
    # (b) Generalization
    axes[1].bar(['Low', 'High', 'Overall'], 
                [results['low_extrap'], results['high_extrap'], results['overall']])
    
    # (c) Training regime visualization
    # Plot c ranges
    
    # (d) Validation criteria
    
    plt.tight_layout()
    return fig
```

### Figure 2: L-Forgetting Results

Similar structure showing EWC vs Baseline comparison.

---

## Task 5: Run Full Pipeline

Create `scripts/run_all.py`:

```python
#!/usr/bin/env python3
"""Run all experiments and generate figures."""

import subprocess
import sys

experiments = [
    'run_l_concept.py',
    'run_l_forgetting.py',
    'run_ablations.py'
]

for exp in experiments:
    print(f"\n{'='*50}")
    print(f"Running {exp}")
    print('='*50)
    
    result = subprocess.run(
        [sys.executable, f'scripts/{exp}'],
        cwd='experiments'
    )
    
    if result.returncode != 0:
        print(f"FAILED: {exp}")
        sys.exit(1)

print("\n✓ All experiments completed successfully")
```

---

## Validation Checklist

After implementing all tasks, verify:

- [ ] L-Concept interpolation error < 5%
- [ ] L-Forgetting (EWC) average accuracy ≥ 85%
- [ ] L-Forgetting (EWC) forgetting rate < 5%
- [ ] FNO error significantly higher than MLP (~28% vs ~4%)
- [ ] Physics-informed error significantly higher than MLP
- [ ] All results saved to `results/` folder
- [ ] Figures generated in `paper/figures/`

## Time Estimates

| Task | Estimated Time |
|------|----------------|
| L-Forgetting script | 2-3 hours |
| FNO model + ablation | 3-4 hours |
| Physics-informed ablation | 1-2 hours |
| Plotting utilities | 1-2 hours |
| Testing & debugging | 2-3 hours |
| **Total** | **~10-15 hours** |

## Notes

- Don't run training commands automatically (per project rules)
- Provide commands for user to execute
- Test with small epochs first before full runs
- Use `configs/default.yaml` for all hyperparameters


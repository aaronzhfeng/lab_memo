
Below is a concrete reproducibility plan for the LabMemo memo’s neural-operator experiments (L‑Concept, L‑Forgetting, plus ablations), assuming you have **no original code**. 

Where the memo is underspecified, I state explicit, reasonable choices so you can implement something that should match the *behavior* and approximate numbers (4.01% interpolation error, 87% task retention, etc.), but you should not expect bit‑for‑bit identical results.

---

## 1. Scope

You need to reproduce:

1. **L‑Concept**: Wave-speed parameter identification for the 1D wave equation with a small training set (≈50 samples) using a simple MLP acting as a “neural operator.”
2. **L‑Forgetting**: Sequential learning on three wave‑dynamics tasks (varying damping coefficients), comparing baseline vs. EWC for catastrophic forgetting.
3. **Ablations**:  
   - Fourier Neural Operator (FNO) baseline.  
   - “Physics‑informed features” + simple MLP baseline.

All experiments are synthetic and purely numerical (no physical lab hardware).

---

## 2. Hardware requirements

### Minimum

- **CPU‑only setup** (you can do everything this way, just slower):
  - 4‑core CPU (any modern Intel/AMD laptop or desktop).
  - 8 GB RAM (16 GB safer).
  - 10 GB free disk (massive overkill; data is tiny, but Python + env + logs add up).

### Recommended (close to paper)

- **Apple Silicon**:
  - MacBook with M1/M2/M3 chip.
  - 16 GB unified memory recommended.
  - macOS 13+.
  - PyTorch with MPS backend enabled (accelerates training; paper states all runs are <60 s on Apple Silicon).  

or

- **NVIDIA GPU**:
  - Linux or Windows.
  - CUDA‑capable GPU with at least 8 GB VRAM (RTX 3060 or better).
  - CUDA 12.x and matching PyTorch build.

Compute load is small. Even a modest laptop will finish all runs in under 1–2 hours of wall‑clock training time; the limiting factor is your coding and debugging time.

---

## 3. Software stack and external tools

### Core software

Use a fresh conda/mamba environment:

- Python 3.10 or 3.11  
- PyTorch (with MPS or CUDA support if available)  
- NumPy, SciPy  
- Matplotlib / Seaborn (for plotting)  
- PyYAML or Hydra (for configs; optional)  
- tqdm (progress bars; optional)

Example environment (conda):

```bash
conda create -n labmemo python=3.10
conda activate labmemo

pip install torch torchvision torchaudio  # pick build for MPS/CUDA
pip install numpy scipy matplotlib tqdm pyyaml
```

### PhysicsNeMo / PDE helpers

The memo says the experiments used **NVIDIA PhysicsNeMo** for wave equation learning. 

You have two options:

1. **Don’t use PhysicsNeMo**  
   Implement the 1D wave equation analytically (recommended; simpler and fully controllable). I outline this in detail below.

2. **Use PhysicsNeMo**  
   - Requires access to NVIDIA’s ecosystem (NGC container or pip package, plus a free NVIDIA Developer account in practice).
   - Overkill for a 1D wave; you’ll still need to adapt examples heavily.

Given you have no original code and a small PDE, I recommend **option 1**.

### External subscriptions / lab tools

- No wet‑lab tools or robotics platforms are used in these experiments.
- Optional:
  - **Weights & Biases / MLflow** for experiment tracking (free tiers exist).
  - **GitHub** (obvious).

There is no paid, physical lab subscription necessary to reproduce the experiments as reported.

---

## 4. Shared mathematical setup (for all experiments)

You need a consistent synthetic generator for wave‑equation data.

### 4.1 PDE and analytic solution

Use the 1D damped wave equation on domain \( x \in [0,1] \):

\[
\frac{\partial^2 u}{\partial t^2} + 2\gamma \frac{\partial u}{\partial t}
= c^2 \frac{\partial^2 u}{\partial x^2}
\]

- \( c \) = wave speed (target parameter for L‑Concept).
- \( \gamma \) = damping coefficient (defines “tasks” for L‑Forgetting).

Pick simple initial and boundary conditions with a known closed‑form solution:

- Boundary: \(u(0,t) = u(1,t) = 0\) (Dirichlet).
- Initial displacement: \( u(x,0) = \sin(\pi x) \).
- Initial velocity: \( \partial u/\partial t(x,0) = 0 \).

The analytic solution with these choices is:

\[
u(x,t) = e^{-\gamma t} \sin(\pi x) \cos(\omega t)\]
\[
\omega = \sqrt{c^2 \pi^2 - \gamma^2}
\]

For the undamped case used in L‑Concept, set \( \gamma = 0 \Rightarrow u(x,t) = \sin(\pi x) \cos(c \pi t) \).

This avoids any numerical PDE solver and guarantees stable, fast data generation.

### 4.2 Discretization

Fix grids for all experiments:

- Spatial grid:  
  - \( N_x = 128 \) points.  
  - \( x_i = i/(N_x - 1), i=0,\dots,N_x-1 \).
- Time grid:  
  - \( N_t = 20 \) time steps.  
  - \( t_k = k \Delta t, k=0,\dots,N_t-1 \).  
  - Let total time \(T = 1.0\), so \( \Delta t = T/(N_t-1) \).

For a given triple \((c, \gamma)\), generate a tensor:

- \(U \in \mathbb{R}^{N_t \times N_x}\), with \(U_{k,i} = u(x_i, t_k)\).

Flatten to a vector of length \(N_t \cdot N_x\) as the MLP input.

### 4.3 Normalization

- Scale input by:
  - Subtract mean over all grid points, divide by standard deviation, **per sample**.
- Optionally log or standard‑scale \(c\) as target (in practice directly predicting \(c\in[1,5]\) is fine).

---

## 5. Experiment 1: L‑Concept (wave‑speed identification from limited data)

Goal: train a neural operator (MLP) that predicts \(c\) from the snapshot tensor \(U\) using **only 50 training samples**.

### 5.1 Data generation

Define distributions:

- Training: \( c \sim \mathcal{U}(1.0, 5.0) \), \( \gamma = 0\).
- Interpolation test: \( c \sim \mathcal{U}(1.0, 5.0) \).
- Low‑extrapolation test: \( c \sim \mathcal{U}(0.2, 1.0) \).
- High‑extrapolation test: \( c \sim \mathcal{U}(5.0, 8.0) \).

Concrete sizes (close to memo):

- Train: 50 samples.
- Interpolation test: 200 samples.
- Low‑extrap test: 200 samples.
- High‑extrap test: 200 samples.

Implementation sketch:

1. Set random seeds (Python, NumPy, PyTorch) for reproducibility.
2. For each sample, draw \(c\), compute \(U(x,t)\) with analytic formula, flatten to vector.
3. Normalize sample vector.
4. Save datasets as `.npz` or custom format for reuse.

### 5.2 Model architecture (MLP “neural operator”)

Input dimension: \( D_{\text{in}} = N_x \cdot N_t = 128 \cdot 20 = 2560\).

Example architecture (simple but expressive):

- Layer 1: Linear(2560 → 1024), ReLU
- Layer 2: Linear(1024 → 512), ReLU
- Layer 3: Linear(512 → 256), ReLU
- Layer 4 (output): Linear(256 → 1)  (scalar \(c\))

No dropout needed at this scale. Use `torch.nn.Sequential`.

### 5.3 Training configuration

- Loss: Mean Squared Error (MSE) between predicted \( \hat{c} \) and true \(c\).
- Optimizer: Adam
  - Learning rate: 1e−3
  - Weight decay: 1e−4
- Batch size: 16 (for 50 samples this is fine).
- Epochs: 500
- Early stopping (optional): if validation MSE doesn’t improve for 50 epochs.

You can split the 50 training samples into:

- 40 train / 10 validation (for early stopping).

### 5.4 Evaluation metrics

For each test set (interp, low‑extra, high‑extra):

1. Compute predictions \( \hat{c}_i \).
2. For each sample, compute relative error:
   \[
   e_i = \left|\hat{c}_i - c_i\right| / c_i
   \]
3. Report:
   - Mean (%): \(100 \cdot \text{mean}(e_i)\).
   - Standard deviation.

Targets (from memo):

- Interpolation:
  - Mean error ≈ 4.01% (±7.18% in memo; any value under 5% is acceptable).
- Extrapolation:
  - Expect large errors (order 20–100%+), especially in low‑extrap; this is fine and actually supports the paper’s point.

If you don’t hit <5%:

- Increase model capacity slightly (e.g., add one more hidden layer or increase widths).
- Train a bit longer (e.g., 1000 epochs).
- Double‑check data generation and normalization.

### 5.5 Run time

On an M1/M2 laptop with MPS:

- Data generation: < 1 minute.
- Training: 500 epochs on 50 samples: well under 1 minute.
- Evaluation and plotting: < 1 minute.

On CPU‑only laptop: maybe 2–3 minutes total.

---

## 6. Experiment 2: L‑Forgetting (sequential tasks with EWC)

Goal: show that explicit memory protection (EWC) preserves performance on earlier wave tasks when trained sequentially on new tasks.

The memo mentions three tasks with **varying damping coefficients** and reports average accuracy and “forgetting rate” with and without EWC. 

You need to construct:

- A classification or regression‑with‑threshold problem per task.
- A sequential training schedule: Task A → Task B → Task C.
- EWC regularization between tasks.

A simple, faithful design:

### 6.1 Task design

Use the same PDE but with different fixed damping coefficients:

- Task A: \( \gamma_A = 0.1 \)
- Task B: \( \gamma_B = 0.3 \)
- Task C: \( \gamma_C = 0.6 \)

Keep wave speed \(c\) in [1.0, 5.0] for all tasks, but turn the prediction problem into **classification**:

- Discretize \(c\) into 5 classes:
  - Class 0: [1.0, 1.8)
  - Class 1: [1.8, 2.6)
  - Class 2: [2.6, 3.4)
  - Class 3: [3.4, 4.2)
  - Class 4: [4.2, 5.0]

For each task:

- Sample c uniformly in [1.0, 5.0].
- Compute U(x,t) with the corresponding γ.
- Assign label k based on which class interval c falls into.

Dataset sizes:

- Train: 1000 samples per task.
- Test: 200 samples per task.

### 6.2 Model architecture

Reuse exactly the MLP from L‑Concept, but change the output layer:

- Layer 4: Linear(256 → 5) for 5 classes.
- Loss: CrossEntropyLoss.

### 6.3 Baseline (no EWC)

Training schedule:

1. Initialize model θ randomly.
2. Train on Task A
   - 20–30 epochs
   - Batch size 64
   - Adam lr=1e−3
3. Evaluate accuracy on Task A test set; store as `Acc_A_before`.
4. Train on Task B from same θ (no re‑init).
5. Evaluate on Task A and B test sets.
6. Train on Task C.
7. Evaluate on Task A, B, C test sets; store `Acc_A_after`, `Acc_B_after`, `Acc_C_after`.

Metrics:

- Final task accuracies: `Acc_A_after`, `Acc_B_after`, `Acc_C_after`.
- Overall average accuracy:
  \[
  \text{AvgAcc} = \frac{Acc_A_after + Acc_B_after + Acc_C_after}{3}
  \]
- Forgetting rate on Task A:
  \[
  F_A = Acc_A_before - Acc_A_after
  \]

You want:

- AvgAcc ≥ ~0.85.
- F_A noticeably > 0 (e.g., a few percentage points), indicating forgetting.

The memo reports:

- Baseline AvgAcc = 0.868 with Task A dropping to ~79.6% (failing a notional 0.85 threshold).  

You won’t hit these exact numbers, but you should see a clear drop in Task A performance.

### 6.4 EWC implementation

Follow Kirkpatrick et al. (2017):

1. After training on Task A:
   - Save θ\*_A (copy of model parameters).
   - Estimate diagonal Fisher matrix F_A:
     - For each batch in Task A train set:
       - Compute log‑probabilities `logp = log_softmax(outputs)`.
       - For each sample, get log‑prob of true class: `logp_true`.
       - Compute gradient `g = ∂logp_true/∂θ`.
       - Accumulate `F_A += g^2` (element‑wise).
     - At the end, divide F_A by number of samples.
2. For training on Task B:
   - Add regularization term to the loss:
     \[
     L_{\text{EWC}} = L_{\text{CE}} + \frac{\lambda}{2} \sum_i F_{A,i} (\theta_i - \theta^{*}_{A,i})^2
     \]
   - λ is an important hyperparameter; start with λ = 100.

3. After finishing Task B:
   - You can either:
     - Merge F_A and new F_B (e.g., sum), and keep a combined θ\*, or
     - Treat only last task as in the original EWC paper (less faithful to continual learning, but easier).
   - To match the “additive memory” spirit, maintain cumulative Fisher:
     \[
     F_{\text{cum}} = F_A + F_B
     \]
     and store θ\*_cum (e.g., average of θ\*_A and θ\*_B or simply latest θ).

4. For Task C:
   - Use same EWC penalty with cumulative Fisher and θ\*_cum.

Training loop for Task B/C with EWC:

```python
for x, y in dataloader:
    logits = model(x)
    loss_ce = criterion(logits, y)

    ewc_penalty = 0.0
    for (name, param), fisher_val, theta_star in zip(model.named_parameters(), fisher_values, theta_star_values):
        ewc_penalty += torch.sum(fisher_val * (param - theta_star) ** 2)

    loss = loss_ce + (lambda_ewc / 2.0) * ewc_penalty
    loss.backward()
    optimizer.step()
```

Be careful with:

- Not including bias terms in Fisher (optional) if it destabilizes training.
- Clipping gradients if needed.

### 6.5 EWC evaluation

Repeat exactly the evaluation as in the baseline:

- `Acc_A_before` after Task A.
- `Acc_A_after`, `Acc_B_after`, `Acc_C_after` after Task C.
- Average accuracy and forgetting rate.

Targets relative to memo:

- AvgAcc (EWC) ≈ 0.87.
- Forgetting on Task A very small (≈0.1% in memo).  

You should at least see:

- AvgAcc(EWC) ≥ AvgAcc(Baseline).
- F_A(EWC) < F_A(Baseline), ideally by a visible margin.

### 6.6 Run time

On recommended hardware:

- Each training segment (Task A/B/C, 20–30 epochs, 1000 samples) will be < 1 minute with GPU/MPS, ~2–5 minutes CPU.
- Whole sequential run (baseline or EWC) well under 10–15 minutes even on CPU.

---

## 7. Ablations: FNO and physics‑informed features

You need to show that more “fancy” architectures underperform the simple MLP in this regime, as the memo reports large errors for FNO and physics‑informed features.  

### 7.1 FNO baseline

Here you reproduce L‑Concept but replace the MLP with an FNO.

#### a) Data

Use the **same L‑Concept dataset**:

- Inputs: U(x,t) grids.
- Target: scalar c.

For FNO, it’s more natural to treat input as a 2D field:

- Shape: `[batch_size, 1, N_t, N_x]` (1 channel).

#### b) Model

Implement a minimal 2D FNO:

- Follow Li et al. (2021) structure:
  - A few Fourier layers (e.g., 4).
  - 2D FFT on last two dims.
  - Truncate to some modes in time and space (e.g., 12 each).
  - Linear maps in Fourier space.
  - Inverse FFT back to physical space.
  - Global average pooling → fully connected head → scalar.

If you don’t want to write FNO from scratch:

- Take a public FNO implementation (e.g., from the original FNO repo) and adapt shapes and head.

Hyperparameters:

- Modes: 12 (time) × 12 (space).
- Hidden channels: 32 or 64.
- Training: 100–200 epochs, lr=1e−3, batch size = 16 or 32.

Evaluate exactly like L‑Concept (relative error). You should observe:

- Parameter identification error much **higher** than MLP (tens of percent).
- Poor extrapolation as well.

### 7.2 Physics‑informed features + small MLP

Again, reuse L‑Concept dataset, but transform each U(x,t) to a low‑dimensional feature vector before feeding to a small MLP.

Feature engineering example:

For each sample:

- Compute maximum absolute displacement: `A_max = max |U|`.
- Compute mean energy proxy:
  - Approximate spatial gradient with finite differences:
    - `du_dx ≈ (U[:, 1:] - U[:, :-1]) / Δx`
  - Energy feature: mean over time and space of `U^2 + (du_dx)^2`.
- Estimate dominant spatial frequency at final time step:
  - FFT along x at `t = T`.
  - Take frequency index with maximum magnitude (excluding zero).
- Estimate damping proxy:
  - Fit `log |u(x0, t)|` versus t for a fixed x0 (e.g., center point), slope ≈ −γ (for damped tasks, but for L‑Concept γ=0 you’ll just get near‑zero). For that task, you might omit this or keep for consistency.

Concatenate into a feature vector, e.g.:

- `[A_max, energy, dom_freq_idx, fitted_slope]` (4 dims).

Normalize these features across the training set (mean 0, std 1).

Small MLP:

- Input 4.
- Hidden 32 → 16.
- Output 1 scalar c.
- Loss: MSE.

Train 500–1000 epochs (small model, tiny data) and evaluate as in L‑Concept.

You should see that:

- Relative error is significantly higher than the full‑field MLP (e.g., 20–30%+).
- Extrapolation still bad.

That matches the memo’s claim that “physics‑informed feature engineering does not guarantee concept learning” and that simple flexible representations can beat overly structured ones. 

---

## 8. Time required to reproduce everything

Assuming you’re competent with Python/PyTorch but starting from zero code for this project:

### Human time (realistic, not sugar‑coated)

- Environment + basic project boilerplate: 2–4 hours.
- Implement PDE generator (analytic) + dataset pipeline: 2–4 hours.
- Implement L‑Concept MLP experiment, training, and plotting: 4–6 hours.
- Implement L‑Forgetting, including EWC: 6–10 hours (EWC is fiddly to get right).
- Implement FNO baseline: 4–10 hours depending on whether you reuse code.
- Implement physics‑informed features baseline: 3–5 hours.
- Debugging, reruns, hyperparameter nudging to roughly match reported metrics: 1–2 days of intermittent work.

For one person:

- **Fast path (experienced in PyTorch & continual learning)**: ~1.5–2 full working days.
- **More realistic for an undergrad with solid coding skills**: **3–5 days** of focused effort.

### Compute time

On recommended hardware:

- All training and evaluation for all experiments (including several random seeds) fits easily within **2–3 hours** of wall‑clock compute.

---

## 9. Practical checklist

If you want a strict checklist to follow:

1. Set up Git repo and conda environment.
2. Implement analytic generator for u(x,t; c, γ).
3. Generate and save:
   - L‑Concept datasets (train, interp test, low/high extrap).
   - L‑Forgetting datasets (3 tasks, train+test).
4. Implement MLP models for regression and classification.
5. Implement L‑Concept training+evaluation; verify interpolation error < 5%.
6. Implement baseline sequential training (no EWC); measure forgetting.
7. Implement EWC; rerun sequential training; show reduced forgetting.
8. Implement FNO model and training; show it underperforms MLP.
9. Implement physics‑informed features + small MLP; show it underperforms.
10. Re‑run everything with 3 different random seeds; report means and stds.

If you follow the above with reasonable care, you’ll have a defensible reproduction of the memo’s experimental claims without relying on any original code.

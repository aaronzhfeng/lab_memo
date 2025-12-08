# 07 - Scaling Experiments

## GPU Infrastructure Options

This document outlines GPU configurations for running LabMemo experiments at various scales.

---

## Current Experiments (Baseline)

The implemented experiments are lightweight:

| Experiment | Samples | Model Size | Time (est.) |
|------------|---------|------------|-------------|
| L-Concept | 50 | ~3M params | ~2 min |
| L-Forgetting | 3×1000 | ~3M params | ~10 min |
| Ablations (FNO) | 50 | ~500K params | ~10 min |

**Total runtime**: ~25 minutes on any modern GPU

---

## Tier 1: Minimal Setup (Current Experiments)

### 1× A40

| Spec | Value |
|------|-------|
| VRAM | 48 GB |
| RAM | 48 GB |
| vCPU | 9 |
| Cost | $0.20/hr (discounted) |
| Availability | High |

**Best for**: Running all current experiments once

**Estimated cost**: ~$0.10 total

---

## Tier 2: Research Scale (Recommended)

### 4× A40

| Spec | Value |
|------|-------|
| Total VRAM | 192 GB |
| Total RAM | ~192 GB |
| Total vCPU | ~36 |
| Cost | ~$0.80/hr (discounted) |
| Availability | High |

**Best for**:
- Hyperparameter sweeps (4× parallel)
- Multiple random seeds (3-5 seeds simultaneously)
- Extended experiments with larger datasets
- Future scaling of model architectures

**Use cases**:

| Scenario | Approach | Benefit |
|----------|----------|---------|
| HP sweep (100 configs) | 4 parallel runs | 4× faster |
| Multi-seed (5 seeds) | 4+1 parallel | Single session |
| Larger FNO (256 channels) | 1 GPU per model | Room to grow |
| 10× more data | Data parallel | Linear speedup |

---

## Tier 3: High Performance

### 2× H100 PCIe

| Spec | Value |
|------|-------|
| Total VRAM | 160 GB |
| Cost | ~$4.06/hr (discounted) |
| Availability | Medium |

**Best for**:
- Significantly larger models
- Fast iteration on research ideas
- When time is more valuable than cost

### 4× RTX 4090

| Spec | Value |
|------|-------|
| Total VRAM | 96 GB |
| Cost | ~$2.00/hr (discounted) |
| Availability | High |

**Best for**:
- Best price/performance ratio
- PyTorch optimized workloads
- Budget-conscious scaling

---

## Cost Estimates

### Per Session

| Setup | Hourly | 1hr | 4hr | 8hr |
|-------|--------|-----|-----|-----|
| 1× A40 | $0.20 | $0.20 | $0.80 | $1.60 |
| 4× A40 | $0.80 | $0.80 | $3.20 | $6.40 |
| 2× H100 | $4.06 | $4.06 | $16.24 | $32.48 |
| 4× RTX 4090 | $2.00 | $2.00 | $8.00 | $16.00 |

### Per Research Phase

| Phase | Setup | Duration | Cost |
|-------|-------|----------|------|
| Initial validation | 1× A40 | 30 min | ~$0.10 |
| HP tuning | 4× A40 | 4 hr | ~$3.20 |
| Final experiments | 4× A40 | 8 hr | ~$6.40 |
| Paper figures | 1× A40 | 1 hr | ~$0.20 |
| **Total** | | | **~$10** |

---

## Scaling the Experiments

### Data Scaling

```python
# configs/default.yaml modifications for larger experiments

l_concept:
  n_train: 500          # 10× more training data
  n_test_interp: 1000   # More test samples

l_forgetting:
  n_train_per_task: 5000  # 5× more per task
  n_test_per_task: 1000
```

### Model Scaling

```python
# Larger MLP
model:
  hidden_dims: [2048, 1024, 512, 256]  # Deeper network

# Larger FNO
fno:
  modes_time: 16      # More Fourier modes
  modes_x: 32
  hidden_channels: 64  # 2× channels
  n_layers: 6          # More layers
```

### Multi-GPU Training

For distributed training across multiple GPUs:

```python
# Add to scripts for multi-GPU support
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Initialize
dist.init_process_group(backend='nccl')
local_rank = int(os.environ['LOCAL_RANK'])
device = f'cuda:{local_rank}'

# Wrap model
model = DDP(model.to(device), device_ids=[local_rank])
```

### Parallel Hyperparameter Sweep

```bash
# Run different configs on different GPUs
CUDA_VISIBLE_DEVICES=0 python scripts/run_l_concept.py --lr 0.001 &
CUDA_VISIBLE_DEVICES=1 python scripts/run_l_concept.py --lr 0.0001 &
CUDA_VISIBLE_DEVICES=2 python scripts/run_l_concept.py --lr 0.01 &
CUDA_VISIBLE_DEVICES=3 python scripts/run_l_concept.py --lr 0.0005 &
wait
```

---

## Environment Setup (Cloud GPU)

### RunPod / Lambda Labs / etc.

```bash
# 1. SSH into instance
ssh root@<instance-ip>

# 2. Clone repository
git clone <repo-url> lab_memo
cd lab_memo/experiments

# 3. Setup environment
pip install -r requirements.txt

# 4. Verify GPU
python -c "import torch; print(torch.cuda.device_count(), 'GPUs available')"

# 5. Run experiments
python scripts/run_all.py
```

### Docker (Optional)

```dockerfile
FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

WORKDIR /app
COPY experiments/ .
RUN pip install -r requirements.txt

CMD ["python", "scripts/run_all.py"]
```

---

## Recommendations Summary

| Use Case | Recommended Setup | Est. Cost |
|----------|-------------------|-----------|
| Quick validation | 1× A40 | $0.10 |
| Full reproduction | 1× A40 | $0.20 |
| HP sweep (small) | 4× A40, 2hr | $1.60 |
| HP sweep (large) | 4× A40, 8hr | $6.40 |
| Fast iteration | 2× H100, 4hr | $16.00 |
| Extended research | 4× A40, 40hr/wk | $32/wk |

---

## Notes

1. **Start small**: Begin with 1× A40 to validate everything works
2. **Scale gradually**: Only move to 4× A40 when parallelism is needed
3. **Spot instances**: Use spot/interruptible instances for non-critical runs (50-80% cheaper)
4. **Checkpointing**: Save model checkpoints frequently when using spot instances
5. **Data persistence**: Mount persistent storage for datasets and results


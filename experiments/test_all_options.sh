#!/bin/bash
# Test all three options using the actual experiment script

cd /root/lab_memo/experiments

echo "============================================================"
echo "Testing all options for improving extrapolation"
echo "============================================================"

# Backup original config
cp configs/default.yaml configs/default.yaml.backup

# BASELINE - run existing config
echo ""
echo ">>> BASELINE (Original config)"
python scripts/run_l_concept.py 2>&1 | grep -E "(Interpolation|Extrapolation|Mean Relative Error|Overall|PASS|FAIL)"

# OPTION 1: Wider training range
echo ""
echo ">>> OPTION 1: Wider training range [0.5, 6.5]"
cat > configs/default.yaml << 'EOF'
seed: 42
data:
  nx: 128
  nt: 20
  t_max: 1.0
  c_train: [0.5, 6.5]
  c_interp: [0.5, 6.5]
  c_extrap_low: [0.2, 0.5]
  c_extrap_high: [6.5, 8.0]
l_concept:
  n_train: 50
  n_test_interp: 200
  n_test_extrap_low: 200
  n_test_extrap_high: 200
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
    dropout: 0.0
  training:
    epochs: 500
    batch_size: 16
    lr: 0.001
    weight_decay: 0.0001
    early_stopping_patience: 50
    val_split: 0.2
l_forgetting:
  tasks:
    A: 0.1
    B: 0.3
    C: 0.6
  n_train_per_task: 1000
  n_test_per_task: 200
  n_classes: 5
  class_boundaries: [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
  training:
    epochs_per_task: 30
    batch_size: 64
    lr: 0.001
  ewc:
    lambda: 100.0
    fisher_samples: null
ablations:
  fno:
    modes_time: 12
    modes_space: 12
    hidden_channels: 32
    n_layers: 4
    epochs: 200
    lr: 0.001
    batch_size: 16
  physics_mlp:
    feature_dim: 4
    hidden_dims: [32, 16]
    epochs: 1000
    lr: 0.001
output:
  save_checkpoints: true
  save_predictions: true
  plot_results: true
EOF
python scripts/run_l_concept.py 2>&1 | grep -E "(Interpolation|Extrapolation|Mean Relative Error|Overall|PASS|FAIL)"

# OPTION 2: More samples + dropout
echo ""
echo ">>> OPTION 2: 100 samples + dropout=0.1"
cat > configs/default.yaml << 'EOF'
seed: 42
data:
  nx: 128
  nt: 20
  t_max: 1.0
  c_train: [1.0, 5.0]
  c_interp: [1.0, 5.0]
  c_extrap_low: [0.2, 1.0]
  c_extrap_high: [5.0, 8.0]
l_concept:
  n_train: 100
  n_test_interp: 200
  n_test_extrap_low: 200
  n_test_extrap_high: 200
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
    dropout: 0.1
  training:
    epochs: 500
    batch_size: 16
    lr: 0.001
    weight_decay: 0.0001
    early_stopping_patience: 50
    val_split: 0.2
l_forgetting:
  tasks:
    A: 0.1
    B: 0.3
    C: 0.6
  n_train_per_task: 1000
  n_test_per_task: 200
  n_classes: 5
  class_boundaries: [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
  training:
    epochs_per_task: 30
    batch_size: 64
    lr: 0.001
  ewc:
    lambda: 100.0
    fisher_samples: null
ablations:
  fno:
    modes_time: 12
    modes_space: 12
    hidden_channels: 32
    n_layers: 4
    epochs: 200
    lr: 0.001
    batch_size: 16
  physics_mlp:
    feature_dim: 4
    hidden_dims: [32, 16]
    epochs: 1000
    lr: 0.001
output:
  save_checkpoints: true
  save_predictions: true
  plot_results: true
EOF
python scripts/run_l_concept.py 2>&1 | grep -E "(Interpolation|Extrapolation|Mean Relative Error|Overall|PASS|FAIL)"

# OPTION 3: Narrower extrapolation test
echo ""
echo ">>> OPTION 3: Narrower extrapolation [0.7-1.0] and [5.0-6.0]"
cat > configs/default.yaml << 'EOF'
seed: 42
data:
  nx: 128
  nt: 20
  t_max: 1.0
  c_train: [1.0, 5.0]
  c_interp: [1.0, 5.0]
  c_extrap_low: [0.7, 1.0]
  c_extrap_high: [5.0, 6.0]
l_concept:
  n_train: 50
  n_test_interp: 200
  n_test_extrap_low: 200
  n_test_extrap_high: 200
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
    dropout: 0.0
  training:
    epochs: 500
    batch_size: 16
    lr: 0.001
    weight_decay: 0.0001
    early_stopping_patience: 50
    val_split: 0.2
l_forgetting:
  tasks:
    A: 0.1
    B: 0.3
    C: 0.6
  n_train_per_task: 1000
  n_test_per_task: 200
  n_classes: 5
  class_boundaries: [1.0, 1.8, 2.6, 3.4, 4.2, 5.0]
  model:
    hidden_dims: [1024, 512, 256]
    activation: relu
  training:
    epochs_per_task: 30
    batch_size: 64
    lr: 0.001
  ewc:
    lambda: 100.0
    fisher_samples: null
ablations:
  fno:
    modes_time: 12
    modes_space: 12
    hidden_channels: 32
    n_layers: 4
    epochs: 200
    lr: 0.001
    batch_size: 16
  physics_mlp:
    feature_dim: 4
    hidden_dims: [32, 16]
    epochs: 1000
    lr: 0.001
output:
  save_checkpoints: true
  save_predictions: true
  plot_results: true
EOF
python scripts/run_l_concept.py 2>&1 | grep -E "(Interpolation|Extrapolation|Mean Relative Error|Overall|PASS|FAIL)"

# Restore original config
mv configs/default.yaml.backup configs/default.yaml

echo ""
echo "============================================================"
echo "Tests complete! Original config restored."
echo "============================================================"


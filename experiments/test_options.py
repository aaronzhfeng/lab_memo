#!/usr/bin/env python3
"""Test three options for improving generalization."""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import yaml
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path

from src.data.wave_equation import WaveEquationGenerator
from src.data.datasets import LConceptDataset
from src.models.mlp import MLPRegressor
from src.utils.seed import set_seed

def train_model(model, train_loader, val_loader, device, epochs=500, lr=0.001, patience=50):
    """Train with early stopping."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)
    criterion = nn.MSELoss()
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(epochs):
        model.train()
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            pred = model(X)
            loss = criterion(pred.squeeze(), y)
            loss.backward()
            optimizer.step()
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                pred = model(X)
                val_loss += criterion(pred.squeeze(), y).item()
        val_loss /= len(val_loader)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    return epoch + 1

def run_experiment(config, name):
    """Run L-Concept experiment with given config."""
    print(f"\n{'='*60}")
    print(f"Testing: {name}")
    print(f"{'='*60}")
    
    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Data generation
    data_cfg = config['data']
    l_concept_cfg = config['l_concept']
    
    gen = WaveEquationGenerator(
        nx=data_cfg['nx'],
        nt=data_cfg['nt'],
        t_max=data_cfg['t_max']
    )
    
    # Generate datasets
    X_train, y_train = gen.generate_dataset(
        n_samples=l_concept_cfg['n_train'],
        c_range=tuple(data_cfg['c_train']),
        seed=42
    )
    
    X_interp, y_interp = gen.generate_dataset(
        n_samples=l_concept_cfg['n_test_interp'],
        c_range=tuple(data_cfg['c_interp']),
        seed=100
    )
    
    X_extrap_low, y_extrap_low = gen.generate_dataset(
        n_samples=l_concept_cfg['n_test_extrap_low'],
        c_range=tuple(data_cfg['c_extrap_low']),
        seed=200
    )
    
    X_extrap_high, y_extrap_high = gen.generate_dataset(
        n_samples=l_concept_cfg['n_test_extrap_high'],
        c_range=tuple(data_cfg['c_extrap_high']),
        seed=300
    )
    
    # Create datasets and loaders
    n_val = int(len(X_train) * 0.2)
    train_dataset = LConceptDataset(X_train[:-n_val], y_train[:-n_val])
    val_dataset = LConceptDataset(X_train[-n_val:], y_train[-n_val:])
    
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=16)
    
    # Create model
    model_cfg = l_concept_cfg['model']
    model = MLPRegressor(
        input_dim=gen.get_input_dim(),
        hidden_dims=model_cfg['hidden_dims'],
        activation=model_cfg['activation'],
        dropout=model_cfg.get('dropout', 0.0)
    ).to(device)
    
    # Train
    epochs_trained = train_model(model, train_loader, val_loader, device)
    
    # Evaluate
    model.eval()
    with torch.no_grad():
        # Interpolation
        X_t = torch.tensor(X_interp, device=device)
        preds = model(X_t).cpu().numpy().flatten()
        interp_error = np.mean(np.abs(preds - y_interp) / y_interp) * 100
        
        # Low extrapolation
        X_t = torch.tensor(X_extrap_low, device=device)
        preds = model(X_t).cpu().numpy().flatten()
        low_error = np.mean(np.abs(preds - y_extrap_low) / y_extrap_low) * 100
        
        # High extrapolation
        X_t = torch.tensor(X_extrap_high, device=device)
        preds = model(X_t).cpu().numpy().flatten()
        high_error = np.mean(np.abs(preds - y_extrap_high) / y_extrap_high) * 100
    
    overall_extrap = (low_error + high_error) / 2
    
    print(f"  Config: train={l_concept_cfg['n_train']} samples, "
          f"c_train={data_cfg['c_train']}, dropout={model_cfg.get('dropout', 0.0)}")
    print(f"  Extrap ranges: low={data_cfg['c_extrap_low']}, high={data_cfg['c_extrap_high']}")
    print(f"  Epochs: {epochs_trained}")
    print(f"\n  Results:")
    print(f"    Interpolation: {interp_error:.2f}% {'✓' if interp_error < 5 else '✗'}")
    print(f"    Low Extrap: {low_error:.2f}%")
    print(f"    High Extrap: {high_error:.2f}%")
    print(f"    Overall Extrap: {overall_extrap:.2f}%")
    
    return {
        'name': name,
        'interp': interp_error,
        'extrap_low': low_error,
        'extrap_high': high_error,
        'overall_extrap': overall_extrap
    }

def main():
    # Load base config
    config_path = Path(__file__).parent / 'configs' / 'default.yaml'
    with open(config_path) as f:
        base_config = yaml.safe_load(f)
    
    results = []
    
    # BASELINE
    config = copy.deepcopy(base_config)
    results.append(run_experiment(config, "BASELINE"))
    
    # OPTION 1: Widen training range
    config = copy.deepcopy(base_config)
    config['data']['c_train'] = [0.5, 6.5]
    config['data']['c_interp'] = [0.5, 6.5]
    config['data']['c_extrap_low'] = [0.2, 0.5]
    config['data']['c_extrap_high'] = [6.5, 8.0]
    results.append(run_experiment(config, "OPT1: Wide train [0.5,6.5]"))
    
    # OPTION 2: More samples + dropout
    config = copy.deepcopy(base_config)
    config['l_concept']['n_train'] = 100
    config['l_concept']['model']['dropout'] = 0.1
    results.append(run_experiment(config, "OPT2: 100 samples + drop"))
    
    # OPTION 3: Narrower extrapolation
    config = copy.deepcopy(base_config)
    config['data']['c_extrap_low'] = [0.7, 1.0]
    config['data']['c_extrap_high'] = [5.0, 6.0]
    results.append(run_experiment(config, "OPT3: Narrow extrap"))
    
    # Combined best
    config = copy.deepcopy(base_config)
    config['data']['c_train'] = [0.5, 6.0]
    config['data']['c_interp'] = [0.5, 6.0]
    config['data']['c_extrap_low'] = [0.3, 0.5]
    config['data']['c_extrap_high'] = [6.0, 7.0]
    config['l_concept']['n_train'] = 100
    config['l_concept']['model']['dropout'] = 0.1
    results.append(run_experiment(config, "COMBINED"))
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY COMPARISON")
    print("="*80)
    print(f"{'Option':<30} {'Interp':<12} {'Low Ext':<12} {'High Ext':<12} {'Overall Ext':<12}")
    print("-"*80)
    for r in results:
        status = "✓" if r['interp'] < 5.0 else "✗"
        print(f"{r['name']:<30} {r['interp']:>6.2f}% {status}   {r['extrap_low']:>8.2f}%   {r['extrap_high']:>8.2f}%   {r['overall_extrap']:>8.2f}%")
    
    print("\n" + "="*80)
    print("RECOMMENDATION:")
    best = min(results, key=lambda x: x['overall_extrap'])
    print(f"  Best overall extrapolation: {best['name']} ({best['overall_extrap']:.2f}%)")
    best_interp = min([r for r in results if r['interp'] < 5], key=lambda x: x['interp'])
    print(f"  Best interpolation (passing): {best_interp['name']} ({best_interp['interp']:.2f}%)")

if __name__ == '__main__':
    main()

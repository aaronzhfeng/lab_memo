#!/usr/bin/env python3
"""
L-Concept Experiment: Wave speed identification from limited data.

Target: < 5% interpolation error from 50 training samples.

This script saves comprehensive results including:
- Training history (loss curves per epoch)
- Model checkpoints
- Predictions and targets for all splits
- Config snapshot
- JSON summary with all metrics
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import numpy as np
import yaml
from pathlib import Path

from src.data.wave_equation import WaveEquationGenerator
from src.data.datasets import create_data_loaders, LConceptDataset
from src.models.mlp import MLPRegressor, count_parameters
from src.training.trainer import Trainer
from src.utils.seed import set_seed, get_device
from src.utils.metrics import compute_regression_metrics
from src.utils.logging import ExperimentLogger


def main():
    # Load config
    config_path = Path(__file__).parent.parent / 'configs' / 'default.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup
    set_seed(config['seed'])
    device = get_device()
    print(f"Using device: {device}")
    
    # Initialize logger
    results_dir = Path(__file__).parent.parent / 'results'
    logger = ExperimentLogger("l_concept", base_dir=results_dir, use_timestamp=True)
    logger.log_config(config)
    logger.log_message(f"Starting L-Concept experiment on device: {device}")
    
    # Data config
    data_cfg = config['data']
    exp_cfg = config['l_concept']
    
    # Generate data
    print("\n=== Generating Data ===")
    generator = WaveEquationGenerator(
        nx=data_cfg['nx'],
        nt=data_cfg['nt'],
        t_max=data_cfg['t_max']
    )
    
    input_dim = generator.get_input_dim()
    print(f"Input dimension: {input_dim}")
    logger.log_message(f"Input dimension: {input_dim}")
    
    # Training data
    X_train, y_train = generator.generate_dataset(
        n_samples=exp_cfg['n_train'],
        c_range=tuple(data_cfg['c_train']),
        seed=config['seed']
    )
    print(f"Training: {len(X_train)} samples, c ∈ {data_cfg['c_train']}")
    
    # Test datasets
    X_interp, y_interp = generator.generate_dataset(
        n_samples=exp_cfg['n_test_interp'],
        c_range=tuple(data_cfg['c_interp']),
        seed=config['seed'] + 1
    )
    print(f"Interpolation test: {len(X_interp)} samples")
    
    X_extrap_low, y_extrap_low = generator.generate_dataset(
        n_samples=exp_cfg['n_test_extrap_low'],
        c_range=tuple(data_cfg['c_extrap_low']),
        seed=config['seed'] + 2
    )
    print(f"Low extrapolation test: {len(X_extrap_low)} samples, c ∈ {data_cfg['c_extrap_low']}")
    
    X_extrap_high, y_extrap_high = generator.generate_dataset(
        n_samples=exp_cfg['n_test_extrap_high'],
        c_range=tuple(data_cfg['c_extrap_high']),
        seed=config['seed'] + 3
    )
    print(f"High extrapolation test: {len(X_extrap_high)} samples, c ∈ {data_cfg['c_extrap_high']}")
    
    # Log data statistics
    logger.log_metrics({
        "n_train": len(X_train),
        "n_test_interp": len(X_interp),
        "n_test_extrap_low": len(X_extrap_low),
        "n_test_extrap_high": len(X_extrap_high),
        "c_train_min": data_cfg['c_train'][0],
        "c_train_max": data_cfg['c_train'][1],
    }, category="data")
    
    # Create data loaders
    train_cfg = exp_cfg['training']
    loaders = create_data_loaders(
        X_train, y_train,
        X_interp, y_interp,
        batch_size=train_cfg['batch_size'],
        val_split=train_cfg['val_split'],
        seed=config['seed']
    )
    
    # Create model
    print("\n=== Creating Model ===")
    model_cfg = exp_cfg['model']
    model = MLPRegressor(
        input_dim=input_dim,
        hidden_dims=model_cfg['hidden_dims'],
        activation=model_cfg['activation'],
        dropout=model_cfg['dropout']
    )
    n_params = count_parameters(model)
    print(f"Model parameters: {n_params:,}")
    logger.log_metrics({"n_parameters": n_params}, category="model")
    
    # Setup training
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=train_cfg['lr'],
        weight_decay=train_cfg['weight_decay']
    )
    criterion = torch.nn.MSELoss()
    
    trainer = Trainer(model, optimizer, criterion, device)
    
    # Train
    print("\n=== Training ===")
    logger.log_message("Starting training")
    history = trainer.fit(
        loaders['train'],
        loaders.get('val'),
        epochs=train_cfg['epochs'],
        early_stopping_patience=train_cfg['early_stopping_patience'],
        verbose=True
    )
    
    # Save training history
    logger.log_training_history(history, name="training")
    
    # Save model checkpoint
    logger.save_model(
        model, 
        filename="best_model.pt",
        optimizer=optimizer,
        epoch=len(history['train_loss']),
        extra_info={"input_dim": input_dim, "hidden_dims": model_cfg['hidden_dims']}
    )
    
    # Evaluate
    print("\n=== Evaluation ===")
    logger.log_message("Starting evaluation")
    
    # Interpolation
    interp_loader = create_data_loaders(
        X_train, y_train, X_interp, y_interp,
        batch_size=train_cfg['batch_size']
    )['test']
    interp_result = trainer.evaluate(interp_loader, return_predictions=True)
    interp_metrics = compute_regression_metrics(
        interp_result['predictions'].numpy(),
        interp_result['targets'].numpy()
    )
    
    # Save interpolation predictions
    logger.log_predictions(
        interp_result['predictions'].numpy(),
        interp_result['targets'].numpy(),
        split="interp",
        extra_data={"wave_speeds": y_interp}
    )
    
    print(f"\nInterpolation (c ∈ {data_cfg['c_interp']}):")
    print(f"  Mean Relative Error: {interp_metrics['mean_rel_error_pct']:.2f}% ± {interp_metrics['std_rel_error_pct']:.2f}%")
    print(f"  Target: < 5%  →  {'✓ PASS' if interp_metrics['mean_rel_error_pct'] < 5 else '✗ FAIL'}")
    
    logger.log_metrics({
        "mean_rel_error_pct": interp_metrics['mean_rel_error_pct'],
        "std_rel_error_pct": interp_metrics['std_rel_error_pct'],
        "mse": interp_metrics['mse'],
        "rmse": interp_metrics['rmse'],
        "target_pct": 5.0,
        "passed": interp_metrics['mean_rel_error_pct'] < 5
    }, category="interp")
    
    # Low extrapolation
    extrap_low_dataset = LConceptDataset(X_extrap_low, y_extrap_low)
    extrap_low_loader = torch.utils.data.DataLoader(extrap_low_dataset, batch_size=32)
    extrap_low_result = trainer.evaluate(extrap_low_loader, return_predictions=True)
    extrap_low_metrics = compute_regression_metrics(
        extrap_low_result['predictions'].numpy(),
        extrap_low_result['targets'].numpy()
    )
    
    # Save low extrapolation predictions
    logger.log_predictions(
        extrap_low_result['predictions'].numpy(),
        extrap_low_result['targets'].numpy(),
        split="extrap_low",
        extra_data={"wave_speeds": y_extrap_low}
    )
    
    print(f"\nLow Extrapolation (c ∈ {data_cfg['c_extrap_low']}):")
    print(f"  Mean Relative Error: {extrap_low_metrics['mean_rel_error_pct']:.2f}% ± {extrap_low_metrics['std_rel_error_pct']:.2f}%")
    
    logger.log_metrics({
        "mean_rel_error_pct": extrap_low_metrics['mean_rel_error_pct'],
        "std_rel_error_pct": extrap_low_metrics['std_rel_error_pct'],
        "mse": extrap_low_metrics['mse'],
        "rmse": extrap_low_metrics['rmse'],
    }, category="extrap_low")
    
    # High extrapolation
    extrap_high_dataset = LConceptDataset(X_extrap_high, y_extrap_high)
    extrap_high_loader = torch.utils.data.DataLoader(extrap_high_dataset, batch_size=32)
    extrap_high_result = trainer.evaluate(extrap_high_loader, return_predictions=True)
    extrap_high_metrics = compute_regression_metrics(
        extrap_high_result['predictions'].numpy(),
        extrap_high_result['targets'].numpy()
    )
    
    # Save high extrapolation predictions
    logger.log_predictions(
        extrap_high_result['predictions'].numpy(),
        extrap_high_result['targets'].numpy(),
        split="extrap_high",
        extra_data={"wave_speeds": y_extrap_high}
    )
    
    print(f"\nHigh Extrapolation (c ∈ {data_cfg['c_extrap_high']}):")
    print(f"  Mean Relative Error: {extrap_high_metrics['mean_rel_error_pct']:.2f}% ± {extrap_high_metrics['std_rel_error_pct']:.2f}%")
    
    logger.log_metrics({
        "mean_rel_error_pct": extrap_high_metrics['mean_rel_error_pct'],
        "std_rel_error_pct": extrap_high_metrics['std_rel_error_pct'],
        "mse": extrap_high_metrics['mse'],
        "rmse": extrap_high_metrics['rmse'],
    }, category="extrap_high")
    
    # Summary
    overall_extrap = (extrap_low_metrics['mean_rel_error_pct'] + extrap_high_metrics['mean_rel_error_pct']) / 2
    
    print("\n" + "="*50)
    print("SUMMARY: L-Concept Experiment")
    print("="*50)
    print(f"Training samples: {exp_cfg['n_train']}")
    print(f"Training epochs: {len(history['train_loss'])}")
    print(f"Interpolation Error: {interp_metrics['mean_rel_error_pct']:.2f}% (target: < 5%)")
    print(f"Low Extrapolation Error: {extrap_low_metrics['mean_rel_error_pct']:.2f}%")
    print(f"High Extrapolation Error: {extrap_high_metrics['mean_rel_error_pct']:.2f}%")
    print(f"Overall Extrapolation Error: {overall_extrap:.2f}%")
    
    # Log summary metrics
    logger.log_metrics({
        "interp_error_pct": interp_metrics['mean_rel_error_pct'],
        "extrap_low_error_pct": extrap_low_metrics['mean_rel_error_pct'],
        "extrap_high_error_pct": extrap_high_metrics['mean_rel_error_pct'],
        "overall_extrap_error_pct": overall_extrap,
        "training_epochs": len(history['train_loss']),
        "final_train_loss": history['train_loss'][-1],
        "final_val_loss": history['val_loss'][-1] if history['val_loss'] else None,
    }, category="summary")
    
    # Finalize logger
    logger.finalize(status="completed")
    
    results = {
        'interp': interp_metrics,
        'extrap_low': extrap_low_metrics,
        'extrap_high': extrap_high_metrics,
        'history': history,
        'exp_dir': str(logger.exp_dir)
    }
    
    return results


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
L-Forgetting Experiment: Catastrophic forgetting prevention via EWC.

Tasks: 3 wave dynamics tasks with different damping coefficients (γ = 0.1, 0.3, 0.6)
Target: ≥ 85% average accuracy, < 5% forgetting with EWC
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import torch
import torch.nn as nn
import numpy as np
import yaml
from pathlib import Path
from copy import deepcopy

from src.data.wave_equation import WaveEquationGenerator
from src.data.datasets import LForgettingDataset
from src.models.mlp import MLPClassifier, count_parameters
from src.training.trainer import Trainer
from src.training.ewc import EWC
from src.utils.seed import set_seed, get_device
from src.utils.metrics import compute_classification_metrics, compute_forgetting


def create_task_data(generator, gamma, n_train, n_test, c_range, class_boundaries, seed):
    """Generate data for a single task."""
    X_train, y_train = generator.generate_dataset(
        n_samples=n_train,
        c_range=c_range,
        gamma=gamma,
        seed=seed
    )
    X_test, y_test = generator.generate_dataset(
        n_samples=n_test,
        c_range=c_range,
        gamma=gamma,
        seed=seed + 1000
    )
    
    train_dataset = LForgettingDataset(X_train, y_train, class_boundaries)
    test_dataset = LForgettingDataset(X_test, y_test, class_boundaries)
    
    return train_dataset, test_dataset


def evaluate_all_tasks(model, test_loaders, device):
    """Evaluate model on all tasks."""
    model.eval()
    results = {}
    
    with torch.no_grad():
        for task_name, loader in test_loaders.items():
            correct = 0
            total = 0
            
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                preds = outputs.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += len(y)
            
            results[task_name] = correct / total
    
    return results


def run_sequential_training(model, train_loaders, test_loaders, config, device, use_ewc=False):
    """
    Run sequential training across tasks.
    
    Args:
        model: Neural network model
        train_loaders: Dict of task_name -> DataLoader
        test_loaders: Dict of task_name -> DataLoader
        config: Configuration dict
        device: Training device
        use_ewc: Whether to use EWC regularization
        
    Returns:
        Dict with training history and final metrics
    """
    task_order = ['A', 'B', 'C']
    train_cfg = config['l_forgetting']['training']
    ewc_cfg = config['l_forgetting']['ewc']
    
    # Initialize EWC if needed
    ewc = EWC(model, device) if use_ewc else None
    
    history = {
        'task_trained': [],
        'accuracies': [],  # List of dicts with accuracy on each task
    }
    
    for task_idx, task_name in enumerate(task_order):
        print(f"\n--- Training on Task {task_name} (γ = {config['l_forgetting']['tasks'][task_name]}) ---")
        
        # Setup optimizer (fresh for each task)
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg['lr'])
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        model.train()
        for epoch in range(train_cfg['epochs_per_task']):
            total_loss = 0
            n_batches = 0
            
            for x, y in train_loaders[task_name]:
                x, y = x.to(device), y.to(device)
                
                optimizer.zero_grad()
                outputs = model(x)
                loss = criterion(outputs, y)
                
                # Add EWC penalty if enabled and not first task
                if ewc is not None and ewc.n_tasks > 0:
                    ewc_loss = ewc.penalty(model)
                    loss = loss + ewc_cfg['lambda'] * ewc_loss
                
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                n_batches += 1
            
            if (epoch + 1) % 10 == 0:
                avg_loss = total_loss / n_batches
                print(f"  Epoch {epoch + 1}/{train_cfg['epochs_per_task']}, Loss: {avg_loss:.4f}")
        
        # Consolidate task into EWC memory
        if ewc is not None:
            print(f"  Consolidating Task {task_name} into EWC memory...")
            ewc.consolidate(train_loaders[task_name])
        
        # Evaluate on all tasks
        accuracies = evaluate_all_tasks(model, test_loaders, device)
        history['task_trained'].append(task_name)
        history['accuracies'].append(accuracies)
        
        print(f"  Accuracies after Task {task_name}:")
        for t, acc in accuracies.items():
            print(f"    Task {t}: {acc*100:.1f}%")
    
    return history


def main():
    # Load config
    config_path = Path(__file__).parent.parent / 'configs' / 'default.yaml'
    with open(config_path) as f:
        config = yaml.safe_load(f)
    
    # Setup
    set_seed(config['seed'])
    device = get_device()
    print(f"Using device: {device}")
    
    # Config shortcuts
    data_cfg = config['data']
    exp_cfg = config['l_forgetting']
    
    # Data generator
    generator = WaveEquationGenerator(
        nx=data_cfg['nx'],
        nt=data_cfg['nt'],
        t_max=data_cfg['t_max']
    )
    input_dim = generator.get_input_dim()
    
    # Class boundaries for discretization
    class_boundaries = exp_cfg['class_boundaries']
    c_range = tuple(data_cfg['c_train'])
    
    print("\n=== Generating Task Data ===")
    
    # Generate data for each task
    train_datasets = {}
    test_datasets = {}
    
    for task_name, gamma in exp_cfg['tasks'].items():
        print(f"Task {task_name}: γ = {gamma}")
        train_ds, test_ds = create_task_data(
            generator=generator,
            gamma=gamma,
            n_train=exp_cfg['n_train_per_task'],
            n_test=exp_cfg['n_test_per_task'],
            c_range=c_range,
            class_boundaries=class_boundaries,
            seed=config['seed'] + ord(task_name)
        )
        train_datasets[task_name] = train_ds
        test_datasets[task_name] = test_ds
        print(f"  Train: {len(train_ds)} samples, Test: {len(test_ds)} samples")
    
    # Create data loaders
    batch_size = exp_cfg['training']['batch_size']
    train_loaders = {
        name: torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=True)
        for name, ds in train_datasets.items()
    }
    test_loaders = {
        name: torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False)
        for name, ds in test_datasets.items()
    }
    
    # ============================================================
    # BASELINE (No EWC)
    # ============================================================
    print("\n" + "="*60)
    print("BASELINE: Sequential Training WITHOUT EWC")
    print("="*60)
    
    set_seed(config['seed'])  # Reset seed for fair comparison
    
    model_baseline = MLPClassifier(
        input_dim=input_dim,
        n_classes=exp_cfg['n_classes'],
        hidden_dims=exp_cfg['model']['hidden_dims']
    ).to(device)
    
    print(f"Model parameters: {count_parameters(model_baseline):,}")
    
    baseline_history = run_sequential_training(
        model=model_baseline,
        train_loaders=train_loaders,
        test_loaders=test_loaders,
        config=config,
        device=device,
        use_ewc=False
    )
    
    # ============================================================
    # EWC
    # ============================================================
    print("\n" + "="*60)
    print("EWC: Sequential Training WITH Elastic Weight Consolidation")
    print("="*60)
    
    set_seed(config['seed'])  # Reset seed for fair comparison
    
    model_ewc = MLPClassifier(
        input_dim=input_dim,
        n_classes=exp_cfg['n_classes'],
        hidden_dims=exp_cfg['model']['hidden_dims']
    ).to(device)
    
    ewc_history = run_sequential_training(
        model=model_ewc,
        train_loaders=train_loaders,
        test_loaders=test_loaders,
        config=config,
        device=device,
        use_ewc=True
    )
    
    # ============================================================
    # RESULTS SUMMARY
    # ============================================================
    print("\n" + "="*60)
    print("RESULTS SUMMARY")
    print("="*60)
    
    # Final accuracies (after all tasks)
    baseline_final = baseline_history['accuracies'][-1]
    ewc_final = ewc_history['accuracies'][-1]
    
    # Accuracy on Task A after training on it (before B and C)
    baseline_A_before = baseline_history['accuracies'][0]['A']
    ewc_A_before = ewc_history['accuracies'][0]['A']
    
    # Accuracy on Task A after all training
    baseline_A_after = baseline_final['A']
    ewc_A_after = ewc_final['A']
    
    # Compute metrics
    baseline_avg = np.mean(list(baseline_final.values()))
    ewc_avg = np.mean(list(ewc_final.values()))
    
    baseline_forgetting = compute_forgetting(baseline_A_before, baseline_A_after)
    ewc_forgetting = compute_forgetting(ewc_A_before, ewc_A_after)
    
    print("\nFinal Task Accuracies:")
    print("-" * 40)
    print(f"{'Task':<10} {'Baseline':>12} {'EWC':>12}")
    print("-" * 40)
    for task in ['A', 'B', 'C']:
        print(f"{task:<10} {baseline_final[task]*100:>11.1f}% {ewc_final[task]*100:>11.1f}%")
    print("-" * 40)
    print(f"{'Average':<10} {baseline_avg*100:>11.1f}% {ewc_avg*100:>11.1f}%")
    
    print("\nForgetting on Task A:")
    print(f"  Baseline: {baseline_forgetting*100:.1f}% (before: {baseline_A_before*100:.1f}%, after: {baseline_A_after*100:.1f}%)")
    print(f"  EWC:      {ewc_forgetting*100:.1f}% (before: {ewc_A_before*100:.1f}%, after: {ewc_A_after*100:.1f}%)")
    
    print("\nValidation:")
    print(f"  Average Accuracy (EWC) ≥ 85%: {ewc_avg*100:.1f}% {'✓ PASS' if ewc_avg >= 0.85 else '✗ FAIL'}")
    print(f"  Forgetting (EWC) < 5%:        {ewc_forgetting*100:.1f}% {'✓ PASS' if ewc_forgetting < 0.05 else '✗ FAIL'}")
    print(f"  EWC improves over Baseline:   {'✓ YES' if ewc_forgetting < baseline_forgetting else '✗ NO'}")
    
    # Save results
    results_dir = Path(__file__).parent.parent / 'results' / 'l_forgetting'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'baseline': {
            'final_accuracies': baseline_final,
            'avg_accuracy': baseline_avg,
            'forgetting_A': baseline_forgetting,
            'history': baseline_history
        },
        'ewc': {
            'final_accuracies': ewc_final,
            'avg_accuracy': ewc_avg,
            'forgetting_A': ewc_forgetting,
            'history': ewc_history
        }
    }
    
    # Save as numpy
    np.savez(
        results_dir / 'results.npz',
        baseline_avg=baseline_avg,
        ewc_avg=ewc_avg,
        baseline_forgetting=baseline_forgetting,
        ewc_forgetting=ewc_forgetting,
        baseline_A=baseline_final['A'],
        baseline_B=baseline_final['B'],
        baseline_C=baseline_final['C'],
        ewc_A=ewc_final['A'],
        ewc_B=ewc_final['B'],
        ewc_C=ewc_final['C']
    )
    
    print(f"\nResults saved to {results_dir}")
    
    return results


if __name__ == '__main__':
    main()


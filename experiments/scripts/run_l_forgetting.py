#!/usr/bin/env python3
"""
L-Forgetting Experiment: Catastrophic forgetting prevention via EWC.

Tasks: 3 wave dynamics tasks with different damping coefficients (γ = 0.1, 0.3, 0.6)
Target: ≥ 85% average accuracy, < 5% forgetting with EWC

This script saves comprehensive results including:
- Training history per task (loss curves per epoch)
- Accuracy trajectories across all tasks during sequential learning
- Model checkpoints (baseline and EWC)
- Predictions and targets for all tasks
- Config snapshot
- JSON summary with all metrics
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
from src.utils.logging import ExperimentLogger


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
            all_preds = []
            all_targets = []
            
            for x, y in loader:
                x, y = x.to(device), y.to(device)
                outputs = model(x)
                preds = outputs.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += len(y)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(y.cpu().numpy())
            
            results[task_name] = {
                'accuracy': correct / total,
                'predictions': np.array(all_preds),
                'targets': np.array(all_targets)
            }
    
    return results


def run_sequential_training(model, train_loaders, test_loaders, config, device, use_ewc=False, logger=None, method_name="baseline"):
    """
    Run sequential training across tasks.
    
    Args:
        model: Neural network model
        train_loaders: Dict of task_name -> DataLoader
        test_loaders: Dict of task_name -> DataLoader
        config: Configuration dict
        device: Training device
        use_ewc: Whether to use EWC regularization
        logger: ExperimentLogger instance
        method_name: Name for logging ("baseline" or "ewc")
        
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
        'training_losses': {},  # Per-task training loss history
        'all_task_accuracies': []  # Accuracy on all tasks after each task
    }
    
    for task_idx, task_name in enumerate(task_order):
        print(f"\n--- Training on Task {task_name} (γ = {config['l_forgetting']['tasks'][task_name]}) ---")
        if logger:
            logger.log_message(f"[{method_name}] Training on Task {task_name}")
        
        # Setup optimizer (fresh for each task)
        optimizer = torch.optim.Adam(model.parameters(), lr=train_cfg['lr'])
        criterion = nn.CrossEntropyLoss()
        
        # Track losses for this task
        task_losses = []
        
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
            
            epoch_loss = total_loss / n_batches
            task_losses.append(epoch_loss)
            
            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch + 1}/{train_cfg['epochs_per_task']}, Loss: {epoch_loss:.4f}")
        
        # Save task training losses
        history['training_losses'][task_name] = task_losses
        
        # Consolidate task into EWC memory
        if ewc is not None:
            print(f"  Consolidating Task {task_name} into EWC memory...")
            ewc.consolidate(train_loaders[task_name])
        
        # Evaluate on all tasks
        eval_results = evaluate_all_tasks(model, test_loaders, device)
        accuracies = {k: v['accuracy'] for k, v in eval_results.items()}
        history['task_trained'].append(task_name)
        history['accuracies'].append(accuracies)
        history['all_task_accuracies'].append(eval_results)
        
        print(f"  Accuracies after Task {task_name}:")
        for t, acc in accuracies.items():
            print(f"    Task {t}: {acc*100:.1f}%")
        
        # Log to logger
        if logger:
            logger.log_metrics({
                f"after_task_{task_name}_acc_A": accuracies['A'],
                f"after_task_{task_name}_acc_B": accuracies['B'],
                f"after_task_{task_name}_acc_C": accuracies['C'],
            }, category=f"{method_name}_trajectory")
    
    # Save training histories per task
    if logger:
        for task_name, losses in history['training_losses'].items():
            logger.log_training_history(
                {'train_loss': losses},
                name=f"{method_name}_task_{task_name}"
            )
    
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
    
    # Initialize logger
    results_dir = Path(__file__).parent.parent / 'results'
    logger = ExperimentLogger("l_forgetting", base_dir=results_dir, use_timestamp=True)
    logger.log_config(config)
    logger.log_message(f"Starting L-Forgetting experiment on device: {device}")
    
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
    
    # Log data stats
    logger.log_metrics({
        "n_train_per_task": exp_cfg['n_train_per_task'],
        "n_test_per_task": exp_cfg['n_test_per_task'],
        "n_classes": exp_cfg['n_classes'],
        "task_A_gamma": exp_cfg['tasks']['A'],
        "task_B_gamma": exp_cfg['tasks']['B'],
        "task_C_gamma": exp_cfg['tasks']['C'],
    }, category="data")
    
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
    logger.log_message("Starting BASELINE training")
    
    set_seed(config['seed'])  # Reset seed for fair comparison
    
    model_baseline = MLPClassifier(
        input_dim=input_dim,
        n_classes=exp_cfg['n_classes'],
        hidden_dims=exp_cfg['model']['hidden_dims']
    ).to(device)
    
    n_params = count_parameters(model_baseline)
    print(f"Model parameters: {n_params:,}")
    logger.log_metrics({"n_parameters": n_params}, category="model")
    
    baseline_history = run_sequential_training(
        model=model_baseline,
        train_loaders=train_loaders,
        test_loaders=test_loaders,
        config=config,
        device=device,
        use_ewc=False,
        logger=logger,
        method_name="baseline"
    )
    
    # Save baseline model
    logger.save_model(model_baseline, filename="baseline_final.pt")
    
    # Save baseline final predictions
    baseline_final_eval = evaluate_all_tasks(model_baseline, test_loaders, device)
    for task_name, eval_result in baseline_final_eval.items():
        logger.log_predictions(
            eval_result['predictions'],
            eval_result['targets'],
            split=f"baseline_task_{task_name}"
        )
    
    # ============================================================
    # EWC
    # ============================================================
    print("\n" + "="*60)
    print("EWC: Sequential Training WITH Elastic Weight Consolidation")
    print("="*60)
    logger.log_message("Starting EWC training")
    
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
        use_ewc=True,
        logger=logger,
        method_name="ewc"
    )
    
    # Save EWC model
    logger.save_model(model_ewc, filename="ewc_final.pt")
    
    # Save EWC final predictions
    ewc_final_eval = evaluate_all_tasks(model_ewc, test_loaders, device)
    for task_name, eval_result in ewc_final_eval.items():
        logger.log_predictions(
            eval_result['predictions'],
            eval_result['targets'],
            split=f"ewc_task_{task_name}"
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
    
    # Validation results
    ewc_avg_pass = ewc_avg >= 0.85
    ewc_forgetting_pass = ewc_forgetting < 0.05
    ewc_improves = ewc_forgetting < baseline_forgetting
    
    print("\nValidation:")
    print(f"  Average Accuracy (EWC) ≥ 85%: {ewc_avg*100:.1f}% {'✓ PASS' if ewc_avg_pass else '✗ FAIL'}")
    print(f"  Forgetting (EWC) < 5%:        {ewc_forgetting*100:.1f}% {'✓ PASS' if ewc_forgetting_pass else '✗ FAIL'}")
    print(f"  EWC improves over Baseline:   {'✓ YES' if ewc_improves else '✗ NO'}")
    
    # Log all metrics
    logger.log_metrics({
        "avg_accuracy": baseline_avg,
        "forgetting_A": baseline_forgetting,
        "acc_A_before": baseline_A_before,
        "acc_A_after": baseline_A_after,
        "final_acc_A": baseline_final['A'],
        "final_acc_B": baseline_final['B'],
        "final_acc_C": baseline_final['C'],
    }, category="baseline")
    
    logger.log_metrics({
        "avg_accuracy": ewc_avg,
        "forgetting_A": ewc_forgetting,
        "acc_A_before": ewc_A_before,
        "acc_A_after": ewc_A_after,
        "final_acc_A": ewc_final['A'],
        "final_acc_B": ewc_final['B'],
        "final_acc_C": ewc_final['C'],
        "lambda": config['l_forgetting']['ewc']['lambda'],
    }, category="ewc")
    
    logger.log_metrics({
        "ewc_avg_accuracy": ewc_avg,
        "ewc_forgetting": ewc_forgetting,
        "baseline_avg_accuracy": baseline_avg,
        "baseline_forgetting": baseline_forgetting,
        "ewc_avg_pass": ewc_avg_pass,
        "ewc_forgetting_pass": ewc_forgetting_pass,
        "ewc_improves_over_baseline": ewc_improves,
        "target_avg_accuracy": 0.85,
        "target_forgetting": 0.05,
    }, category="summary")
    
    # Finalize logger
    logger.finalize(status="completed")
    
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
        },
        'exp_dir': str(logger.exp_dir)
    }
    
    return results


if __name__ == '__main__':
    main()

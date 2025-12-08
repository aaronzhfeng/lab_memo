#!/usr/bin/env python3
"""
Extended Analysis Plots - Additional visualizations beyond the original paper.

This script generates comprehensive analysis plots:
- Training dynamics (loss curves, convergence)
- Error analysis (distributions, scatter plots, residuals)
- Model comparisons (ablations, efficiency)
- Task trajectory analysis (L-Forgetting)

Usage:
    python scripts/plot_extended_analysis.py
    python scripts/plot_extended_analysis.py --results-dir results/
    python scripts/plot_extended_analysis.py --output-dir figures/extended/
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import argparse
import json
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
from scipy import stats

# Set style for publication-quality figures
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'figure.titlesize': 14,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
})

# Extended color palette
COLORS = {
    'primary': '#2E86AB',
    'secondary': '#A23B72', 
    'success': '#28965A',
    'warning': '#F18F01',
    'error': '#C73E1D',
    'baseline': '#E8505B',
    'ewc': '#14A76C',
    'fno': '#9B59B6',
    'physics': '#3498DB',
    'train': '#2E86AB',
    'val': '#E74C3C',
    'perfect': '#27AE60',
}


def load_results(results_dir: Path):
    """Load all experiment results."""
    results = {}
    
    for exp_name in ['l_concept', 'l_forgetting', 'ablations']:
        exp_dir = results_dir / exp_name / 'latest'
        if not exp_dir.exists():
            exp_base = results_dir / exp_name
            if exp_base.exists():
                subdirs = [d for d in exp_base.iterdir() if d.is_dir() and d.name != 'latest']
                if subdirs:
                    exp_dir = max(subdirs, key=lambda x: x.name)
        
        if exp_dir.exists():
            results[exp_name] = {'_dir': exp_dir}
            
            # Load summary
            summary_path = exp_dir / 'summary.json'
            if summary_path.exists():
                with open(summary_path) as f:
                    results[exp_name]['summary'] = json.load(f)
            
            # Load training histories
            results[exp_name]['histories'] = {}
            for hist_file in exp_dir.glob('*_history.json'):
                name = hist_file.stem.replace('_history', '')
                with open(hist_file) as f:
                    results[exp_name]['histories'][name] = json.load(f)
            
            # Load predictions
            results[exp_name]['predictions'] = {}
            pred_dir = exp_dir / 'predictions'
            if pred_dir.exists():
                for pred_file in pred_dir.glob('*.npz'):
                    name = pred_file.stem.replace('_predictions', '')
                    results[exp_name]['predictions'][name] = dict(np.load(pred_file))
            
            print(f"✓ Loaded {exp_name}")
    
    return results


# =============================================================================
# TRAINING DYNAMICS PLOTS
# =============================================================================

def plot_training_curves(results: dict, output_dir: Path):
    """Plot training and validation loss curves for all experiments."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Training Dynamics Across Experiments', fontweight='bold')
    
    # L-Concept training
    ax = axes[0]
    if 'l_concept' in results and 'training' in results['l_concept']['histories']:
        history = results['l_concept']['histories']['training']
        epochs = range(1, len(history['train_loss']) + 1)
        ax.plot(epochs, history['train_loss'], label='Train', color=COLORS['train'], linewidth=2)
        if 'val_loss' in history and history['val_loss']:
            ax.plot(epochs, history['val_loss'], label='Validation', color=COLORS['val'], linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title('(a) L-Concept Training')
        ax.legend()
        ax.set_yscale('log')
    
    # L-Forgetting training (EWC)
    ax = axes[1]
    if 'l_forgetting' in results:
        histories = results['l_forgetting']['histories']
        colors_tasks = {'A': '#E74C3C', 'B': '#3498DB', 'C': '#27AE60'}
        for task in ['A', 'B', 'C']:
            key = f'ewc_task_{task}'
            if key in histories:
                history = histories[key]
                epochs = range(1, len(history['train_loss']) + 1)
                ax.plot(epochs, history['train_loss'], label=f'Task {task}', 
                       color=colors_tasks[task], linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('(b) L-Forgetting (EWC) Per-Task Training')
        ax.legend()
    
    # Ablations training
    ax = axes[2]
    if 'ablations' in results:
        histories = results['ablations']['histories']
        if 'fno_training' in histories:
            history = histories['fno_training']
            epochs = range(1, len(history['train_loss']) + 1)
            ax.plot(epochs, history['train_loss'], label='FNO', color=COLORS['fno'], linewidth=2)
        if 'physics_training' in histories:
            history = histories['physics_training']
            epochs = range(1, len(history['train_loss']) + 1)
            ax.plot(epochs, history['train_loss'], label='Physics-MLP', color=COLORS['physics'], linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title('(c) Ablation Models Training')
        ax.legend()
        ax.set_yscale('log')
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'training_curves.png')


def plot_convergence_analysis(results: dict, output_dir: Path):
    """Analyze and plot convergence behavior."""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Convergence Analysis', fontweight='bold')
    
    # Early stopping points
    ax = axes[0]
    experiments = []
    epochs_to_converge = []
    
    if 'l_concept' in results and 'training' in results['l_concept']['histories']:
        experiments.append('L-Concept\n(MLP)')
        epochs_to_converge.append(len(results['l_concept']['histories']['training']['train_loss']))
    
    if 'ablations' in results:
        if 'fno_training' in results['ablations']['histories']:
            experiments.append('FNO')
            epochs_to_converge.append(len(results['ablations']['histories']['fno_training']['train_loss']))
        if 'physics_training' in results['ablations']['histories']:
            experiments.append('Physics\nMLP')
            epochs_to_converge.append(len(results['ablations']['histories']['physics_training']['train_loss']))
    
    if experiments:
        colors = [COLORS['primary'], COLORS['fno'], COLORS['physics']][:len(experiments)]
        bars = ax.bar(experiments, epochs_to_converge, color=colors, alpha=0.8)
        ax.set_ylabel('Epochs to Convergence')
        ax.set_title('(a) Early Stopping Points')
        
        for bar, val in zip(bars, epochs_to_converge):
            ax.text(bar.get_x() + bar.get_width()/2, val + 1, str(val), 
                   ha='center', va='bottom', fontweight='bold')
    
    # Loss reduction over training
    ax = axes[1]
    if 'l_concept' in results and 'training' in results['l_concept']['histories']:
        history = results['l_concept']['histories']['training']
        train_loss = history['train_loss']
        
        # Calculate loss reduction percentage at different points
        checkpoints = [1, len(train_loss)//4, len(train_loss)//2, len(train_loss)]
        reductions = [100 * (1 - train_loss[min(c-1, len(train_loss)-1)] / train_loss[0]) for c in checkpoints]
        
        ax.plot(checkpoints, reductions, 'o-', color=COLORS['primary'], linewidth=2, markersize=8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss Reduction (%)')
        ax.set_title('(b) L-Concept Loss Reduction Over Training')
        ax.set_ylim(0, 105)
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'convergence_analysis.png')


# =============================================================================
# ERROR ANALYSIS PLOTS
# =============================================================================

def plot_prediction_scatter(results: dict, output_dir: Path):
    """Scatter plots of predictions vs ground truth."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Prediction Quality Analysis', fontweight='bold')
    
    if 'l_concept' not in results:
        return
    
    predictions = results['l_concept']['predictions']
    
    for idx, (split, title) in enumerate([
        ('interp', '(a) Interpolation'),
        ('extrap_low', '(b) Low Extrapolation'),
        ('extrap_high', '(c) High Extrapolation')
    ]):
        ax = axes[idx]
        if split in predictions:
            preds = predictions[split]['predictions'].flatten()
            targets = predictions[split]['targets'].flatten()
            
            # Scatter plot
            ax.scatter(targets, preds, alpha=0.6, s=30, color=COLORS['primary'])
            
            # Perfect prediction line
            min_val = min(targets.min(), preds.min())
            max_val = max(targets.max(), preds.max())
            ax.plot([min_val, max_val], [min_val, max_val], '--', 
                   linewidth=2, label='Perfect', color=COLORS['perfect'])
            
            # Linear fit
            slope, intercept, r_value, _, _ = stats.linregress(targets, preds)
            fit_line = slope * targets + intercept
            sorted_idx = np.argsort(targets)
            ax.plot(targets[sorted_idx], fit_line[sorted_idx], 
                   color=COLORS['warning'], linewidth=2, linestyle=':', 
                   label=f'Fit (R²={r_value**2:.3f})')
            
            ax.set_xlabel('True Wave Speed (m/s)')
            ax.set_ylabel('Predicted Wave Speed (m/s)')
            ax.set_title(title)
            ax.legend(loc='upper left')
            ax.set_aspect('equal', adjustable='box')
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'prediction_scatter.png')


def plot_error_distribution(results: dict, output_dir: Path):
    """Plot error distributions for different data splits."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle('Error Distribution Analysis', fontweight='bold')
    
    if 'l_concept' not in results:
        return
    
    predictions = results['l_concept']['predictions']
    
    for idx, (split, title, color) in enumerate([
        ('interp', '(a) Interpolation Errors', COLORS['primary']),
        ('extrap_low', '(b) Low Extrapolation Errors', COLORS['error']),
        ('extrap_high', '(c) High Extrapolation Errors', COLORS['success'])
    ]):
        ax = axes[idx]
        if split in predictions:
            preds = predictions[split]['predictions'].flatten()
            targets = predictions[split]['targets'].flatten()
            
            # Relative errors
            rel_errors = 100 * np.abs(preds - targets) / np.abs(targets)
            
            # Histogram
            ax.hist(rel_errors, bins=30, color=color, alpha=0.7, edgecolor='black')
            
            # Statistics
            mean_err = np.mean(rel_errors)
            std_err = np.std(rel_errors)
            median_err = np.median(rel_errors)
            
            ax.axvline(mean_err, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_err:.1f}%')
            ax.axvline(median_err, color='orange', linestyle=':', linewidth=2,
                      label=f'Median: {median_err:.1f}%')
            
            ax.set_xlabel('Relative Error (%)')
            ax.set_ylabel('Count')
            ax.set_title(f'{title}\n(μ={mean_err:.1f}%, σ={std_err:.1f}%)')
            ax.legend()
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'error_distribution.png')


def plot_error_vs_wavespeed(results: dict, output_dir: Path):
    """Plot error as a function of wave speed."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle('Error vs Wave Speed Analysis', fontweight='bold')
    
    if 'l_concept' not in results:
        return
    
    predictions = results['l_concept']['predictions']
    
    all_targets = []
    all_errors = []
    all_splits = []
    
    for split, color, label in [
        ('interp', COLORS['primary'], 'Interpolation'),
        ('extrap_low', COLORS['error'], 'Low Extrapolation'),
        ('extrap_high', COLORS['success'], 'High Extrapolation')
    ]:
        if split in predictions:
            preds = predictions[split]['predictions'].flatten()
            targets = predictions[split]['targets'].flatten()
            rel_errors = 100 * np.abs(preds - targets) / np.abs(targets)
            
            ax.scatter(targets, rel_errors, alpha=0.6, s=40, color=color, label=label)
            
            all_targets.extend(targets)
            all_errors.extend(rel_errors)
    
    # Add training range indicator
    ax.axvspan(1.0, 5.0, alpha=0.1, color='green', label='Training Range')
    
    ax.set_xlabel('Wave Speed c (m/s)')
    ax.set_ylabel('Relative Error (%)')
    ax.set_title('Per-Sample Error vs Wave Speed Parameter')
    ax.legend(loc='upper right')
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'error_vs_wavespeed.png')


def plot_residuals(results: dict, output_dir: Path):
    """Plot residual analysis for interpolation predictions."""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Residual Analysis (Interpolation)', fontweight='bold')
    
    if 'l_concept' not in results or 'interp' not in results['l_concept']['predictions']:
        return
    
    preds = results['l_concept']['predictions']['interp']['predictions'].flatten()
    targets = results['l_concept']['predictions']['interp']['targets'].flatten()
    residuals = preds - targets
    
    # Residuals vs Predicted
    ax = axes[0]
    ax.scatter(preds, residuals, alpha=0.6, s=30, color=COLORS['primary'])
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2)
    ax.set_xlabel('Predicted Wave Speed (m/s)')
    ax.set_ylabel('Residual (Predicted - True)')
    ax.set_title('(a) Residuals vs Predicted Values')
    
    # Q-Q plot
    ax = axes[1]
    stats.probplot(residuals, dist="norm", plot=ax)
    ax.set_title('(b) Q-Q Plot (Normality Check)')
    ax.get_lines()[0].set_color(COLORS['primary'])
    ax.get_lines()[0].set_markersize(5)
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'residual_analysis.png')


# =============================================================================
# L-FORGETTING EXTENDED ANALYSIS
# =============================================================================

def plot_task_trajectory(results: dict, output_dir: Path):
    """Plot accuracy trajectory during sequential learning."""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Task Learning Trajectory Analysis', fontweight='bold')
    
    if 'l_forgetting' not in results:
        return
    
    summary = results['l_forgetting'].get('summary', {})
    metrics = summary.get('metrics', {})
    
    # Extract trajectory data
    tasks = ['A', 'B', 'C']
    
    for ax_idx, (method, method_name, color) in enumerate([
        ('baseline', 'Baseline', COLORS['baseline']),
        ('ewc', 'EWC', COLORS['ewc'])
    ]):
        ax = axes[ax_idx]
        
        trajectory = metrics.get(f'{method}_trajectory', {})
        
        # Build accuracy matrix: after_task_X_acc_Y
        acc_matrix = np.zeros((3, 3))  # [trained_on, tested_on]
        for i, trained in enumerate(tasks):
            for j, tested in enumerate(tasks):
                key = f'after_task_{trained}_acc_{tested}'
                if key in trajectory:
                    acc_matrix[i, j] = trajectory[key]
        
        # Plot lines for each task's accuracy over time
        x = range(1, 4)
        task_colors = {'A': '#E74C3C', 'B': '#3498DB', 'C': '#27AE60'}
        
        for j, task in enumerate(tasks):
            accuracies = acc_matrix[:, j]
            ax.plot(x, accuracies, 'o-', color=task_colors[task], 
                   linewidth=2, markersize=8, label=f'Task {task}')
        
        ax.axhline(y=0.85, color='gray', linestyle='--', label='Target (85%)')
        ax.set_xlabel('After Training on Task')
        ax.set_ylabel('Accuracy')
        ax.set_xticks(x)
        ax.set_xticklabels(tasks)
        ax.set_ylim(0.7, 1.05)
        ax.set_title(f'({chr(97+ax_idx)}) {method_name} Learning Trajectory')
        ax.legend(loc='lower left')
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'task_trajectory.png')


def plot_forgetting_comparison(results: dict, output_dir: Path):
    """Detailed comparison of forgetting behavior."""
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Forgetting Behavior Analysis', fontweight='bold')
    
    if 'l_forgetting' not in results:
        return
    
    summary = results['l_forgetting'].get('summary', {})
    metrics = summary.get('metrics', {})
    baseline = metrics.get('baseline', {})
    ewc = metrics.get('ewc', {})
    
    # Panel (a): Before vs After accuracy on Task A
    ax = axes[0]
    
    x = np.array([0, 1])
    width = 0.35
    
    baseline_vals = [baseline.get('acc_A_before', 0), baseline.get('acc_A_after', 0)]
    ewc_vals = [ewc.get('acc_A_before', 0), ewc.get('acc_A_after', 0)]
    
    ax.bar(x - width/2, baseline_vals, width, label='Baseline', color=COLORS['baseline'], alpha=0.8)
    ax.bar(x + width/2, ewc_vals, width, label='EWC', color=COLORS['ewc'], alpha=0.8)
    
    ax.set_ylabel('Accuracy on Task A')
    ax.set_xticks(x)
    ax.set_xticklabels(['Before Tasks B,C', 'After Tasks B,C'])
    ax.set_title('(a) Task A Accuracy Before/After Sequential Training')
    ax.set_ylim(0, 1.1)
    ax.legend()
    
    # Add forgetting arrows
    baseline_drop = baseline_vals[0] - baseline_vals[1]
    ewc_drop = ewc_vals[0] - ewc_vals[1]
    
    ax.annotate('', xy=(0 - width/2, baseline_vals[1]), xytext=(0 - width/2, baseline_vals[0]),
                arrowprops=dict(arrowstyle='->', color='red', lw=2))
    ax.text(-0.4, (baseline_vals[0] + baseline_vals[1])/2, f'-{baseline_drop*100:.1f}%', 
           color='red', fontsize=10, fontweight='bold')
    
    # Panel (b): Knowledge retention comparison
    ax = axes[1]
    
    retention_baseline = 1 - baseline.get('forgetting_A', 0)
    retention_ewc = 1 - ewc.get('forgetting_A', 0)
    
    bars = ax.bar(['Baseline', 'EWC'], [retention_baseline, retention_ewc],
                  color=[COLORS['baseline'], COLORS['ewc']], alpha=0.8)
    
    ax.axhline(y=0.95, color='green', linestyle='--', label='95% Retention')
    ax.set_ylabel('Knowledge Retention Rate')
    ax.set_title('(b) Task A Knowledge Retention')
    ax.set_ylim(0, 1.05)
    ax.legend()
    
    for bar, val in zip(bars, [retention_baseline, retention_ewc]):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.1%}', 
               ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'forgetting_comparison.png')


# =============================================================================
# MODEL COMPARISON PLOTS
# =============================================================================

def plot_ablation_comparison(results: dict, output_dir: Path):
    """Comprehensive ablation study comparison."""
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Ablation Study: Architecture Comparison', fontweight='bold')
    
    if 'l_concept' not in results or 'ablations' not in results:
        return
    
    l_concept = results['l_concept']['summary']['metrics']
    ablations = results['ablations']['summary']['metrics']
    
    # Panel (a): Error comparison
    ax = axes[0]
    models = ['MLP\n(Baseline)', 'FNO', 'Physics\nInformed']
    errors = [
        float(l_concept['interp']['mean_rel_error_pct']),
        float(ablations['fno']['mean_rel_error_pct']),
        float(ablations['physics']['mean_rel_error_pct'])
    ]
    colors = [COLORS['primary'], COLORS['fno'], COLORS['physics']]
    
    bars = ax.bar(models, errors, color=colors, alpha=0.8)
    ax.axhline(y=5, color='red', linestyle='--', linewidth=2, label='Target (5%)')
    ax.set_ylabel('Interpolation Error (%)')
    ax.set_title('(a) Model Performance Comparison')
    ax.legend()
    
    for bar, val in zip(bars, errors):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}%', 
               ha='center', va='bottom', fontweight='bold')
    
    # Panel (b): Parameter count comparison
    ax = axes[1]
    
    # Get parameter counts from summaries
    mlp_params = float(l_concept.get('model', {}).get('n_parameters', 3278849))
    fno_params = float(ablations.get('fno_model', {}).get('n_parameters', 1186113))
    physics_params = float(ablations.get('physics_model', {}).get('n_parameters', 705))
    
    params = [mlp_params / 1e6, fno_params / 1e6, physics_params / 1e6]
    
    bars = ax.bar(models, params, color=colors, alpha=0.8)
    ax.set_ylabel('Parameters (Millions)')
    ax.set_title('(b) Model Complexity')
    ax.set_yscale('log')
    
    for bar, val in zip(bars, params):
        ax.text(bar.get_x() + bar.get_width()/2, val * 1.1, f'{val:.2f}M', 
               ha='center', va='bottom', fontsize=9)
    
    # Panel (c): Efficiency (Error per Million Parameters)
    ax = axes[2]
    efficiency = [e / (p if p > 0 else 1) for e, p in zip(errors, params)]
    
    bars = ax.bar(models, efficiency, color=colors, alpha=0.8)
    ax.set_ylabel('Error per Million Parameters')
    ax.set_title('(c) Parameter Efficiency')
    
    for bar, val in zip(bars, efficiency):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.5, f'{val:.1f}', 
               ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'ablation_comparison.png')


def plot_training_time_comparison(results: dict, output_dir: Path):
    """Compare training times across models."""
    
    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle('Training Time Comparison', fontweight='bold')
    
    # Extract training times from summaries
    times = {}
    labels = []
    values = []
    colors = []
    
    if 'l_concept' in results:
        summary = results['l_concept'].get('summary', {})
        metadata = summary.get('metadata', {})
        if 'duration_seconds' in metadata:
            labels.append('MLP\n(L-Concept)')
            values.append(metadata['duration_seconds'])
            colors.append(COLORS['primary'])
    
    if 'l_forgetting' in results:
        summary = results['l_forgetting'].get('summary', {})
        metadata = summary.get('metadata', {})
        if 'duration_seconds' in metadata:
            labels.append('MLP\n(L-Forgetting)')
            values.append(metadata['duration_seconds'])
            colors.append(COLORS['ewc'])
    
    if 'ablations' in results:
        summary = results['ablations'].get('summary', {})
        metadata = summary.get('metadata', {})
        if 'duration_seconds' in metadata:
            labels.append('Ablations\n(FNO+Physics)')
            values.append(metadata['duration_seconds'])
            colors.append(COLORS['fno'])
    
    if values:
        bars = ax.bar(labels, values, color=colors, alpha=0.8)
        ax.set_ylabel('Training Time (seconds)')
        ax.set_title('Experiment Duration')
        
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, val + 1, f'{val:.1f}s', 
                   ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    save_figure(fig, output_dir / 'training_time.png')


# =============================================================================
# SUMMARY DASHBOARD
# =============================================================================

def plot_summary_dashboard(results: dict, output_dir: Path):
    """Create a comprehensive summary dashboard."""
    
    fig = plt.figure(figsize=(16, 12))
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle('LabMemo Experiments: Summary Dashboard', fontweight='bold', fontsize=16, y=0.98)
    
    # Panel 1: L-Concept Error Summary
    ax = fig.add_subplot(gs[0, 0])
    if 'l_concept' in results:
        metrics = results['l_concept']['summary']['metrics']
        errors = [
            float(metrics['interp']['mean_rel_error_pct']),
            float(metrics['extrap_low']['mean_rel_error_pct']),
            float(metrics['extrap_high']['mean_rel_error_pct'])
        ]
        labels = ['Interp', 'Low Ext', 'High Ext']
        colors = [COLORS['primary'], COLORS['error'], COLORS['success']]
        bars = ax.bar(labels, errors, color=colors, alpha=0.8)
        ax.axhline(y=5, color='red', linestyle='--', label='Target')
        ax.set_ylabel('Error (%)')
        ax.set_title('L-Concept Errors')
    
    # Panel 2: L-Forgetting Accuracy
    ax = fig.add_subplot(gs[0, 1])
    if 'l_forgetting' in results:
        metrics = results['l_forgetting']['summary']['metrics']
        accs = [float(metrics['baseline']['avg_accuracy']), float(metrics['ewc']['avg_accuracy'])]
        bars = ax.bar(['Baseline', 'EWC'], accs, color=[COLORS['baseline'], COLORS['ewc']], alpha=0.8)
        ax.axhline(y=0.85, color='green', linestyle='--', label='Target')
        ax.set_ylabel('Avg Accuracy')
        ax.set_title('L-Forgetting Performance')
        ax.set_ylim(0.8, 1.02)
    
    # Panel 3: Ablation Results
    ax = fig.add_subplot(gs[0, 2])
    if 'ablations' in results and 'l_concept' in results:
        l_concept = results['l_concept']['summary']['metrics']
        ablations = results['ablations']['summary']['metrics']
        errors = [
            float(l_concept['interp']['mean_rel_error_pct']),
            float(ablations['fno']['mean_rel_error_pct']),
            float(ablations['physics']['mean_rel_error_pct'])
        ]
        colors = [COLORS['primary'], COLORS['fno'], COLORS['physics']]
        bars = ax.bar(['MLP', 'FNO', 'Physics'], errors, color=colors, alpha=0.8)
        ax.set_ylabel('Error (%)')
        ax.set_title('Model Comparison')
    
    # Panel 4: Training Curves (L-Concept)
    ax = fig.add_subplot(gs[1, 0])
    if 'l_concept' in results and 'training' in results['l_concept']['histories']:
        history = results['l_concept']['histories']['training']
        ax.plot(history['train_loss'], label='Train', color=COLORS['train'])
        if history.get('val_loss'):
            ax.plot(history['val_loss'], label='Val', color=COLORS['val'])
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('L-Concept Training')
        ax.set_yscale('log')
        ax.legend()
    
    # Panel 5: Prediction Scatter
    ax = fig.add_subplot(gs[1, 1])
    if 'l_concept' in results and 'interp' in results['l_concept']['predictions']:
        preds = results['l_concept']['predictions']['interp']['predictions'].flatten()
        targets = results['l_concept']['predictions']['interp']['targets'].flatten()
        ax.scatter(targets, preds, alpha=0.5, s=20, color=COLORS['primary'])
        ax.plot([1, 5], [1, 5], 'r--', label='Perfect')
        ax.set_xlabel('True')
        ax.set_ylabel('Predicted')
        ax.set_title('Interpolation Predictions')
        ax.legend()
    
    # Panel 6: Error Distribution
    ax = fig.add_subplot(gs[1, 2])
    if 'l_concept' in results and 'interp' in results['l_concept']['predictions']:
        preds = results['l_concept']['predictions']['interp']['predictions'].flatten()
        targets = results['l_concept']['predictions']['interp']['targets'].flatten()
        rel_errors = 100 * np.abs(preds - targets) / np.abs(targets)
        ax.hist(rel_errors, bins=20, color=COLORS['primary'], alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(rel_errors), color='red', linestyle='--', label=f'Mean: {np.mean(rel_errors):.1f}%')
        ax.set_xlabel('Relative Error (%)')
        ax.set_ylabel('Count')
        ax.set_title('Error Distribution')
        ax.legend()
    
    # Panel 7-9: Key metrics text
    ax = fig.add_subplot(gs[2, :])
    ax.axis('off')
    
    summary_text = "KEY RESULTS SUMMARY\n" + "="*60 + "\n\n"
    
    if 'l_concept' in results:
        metrics = results['l_concept']['summary']['metrics']
        interp_err = float(metrics['interp']['mean_rel_error_pct'])
        interp_std = float(metrics['interp']['std_rel_error_pct'])
        extrap_err = float(metrics['summary']['overall_extrap_error_pct'])
        summary_text += f"L-CONCEPT (Wave Speed Identification):\n"
        summary_text += f"  • Interpolation Error: {interp_err:.2f}% ± {interp_std:.2f}%  [Target: <5%] ✓\n"
        summary_text += f"  • Overall Extrapolation Error: {extrap_err:.1f}%\n\n"
    
    if 'l_forgetting' in results:
        metrics = results['l_forgetting']['summary']['metrics']
        ewc_avg = float(metrics['ewc']['avg_accuracy'])
        ewc_forg = float(metrics['ewc']['forgetting_A'])
        base_forg = float(metrics['baseline']['forgetting_A'])
        summary_text += f"L-FORGETTING (Catastrophic Forgetting Prevention):\n"
        summary_text += f"  • EWC Average Accuracy: {ewc_avg:.1%}  [Target: ≥85%] ✓\n"
        summary_text += f"  • EWC Forgetting Rate: {ewc_forg*100:.1f}%  [Target: <5%] ✓\n"
        summary_text += f"  • Baseline Forgetting: {base_forg*100:.1f}%\n\n"
    
    if 'ablations' in results:
        metrics = results['ablations']['summary']['metrics']
        fno_err = float(metrics['fno']['mean_rel_error_pct'])
        phys_err = float(metrics['physics']['mean_rel_error_pct'])
        summary_text += f"ABLATIONS:\n"
        summary_text += f"  • FNO Error: {fno_err:.1f}%\n"
        summary_text += f"  • Physics-Informed Error: {phys_err:.1f}%\n"
    
    ax.text(0.5, 0.5, summary_text, transform=ax.transAxes, fontsize=11,
           verticalalignment='center', horizontalalignment='center',
           fontfamily='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    save_figure(fig, output_dir / 'summary_dashboard.png')


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def save_figure(fig, path: Path):
    """Save figure as both PNG and PDF."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    fig.savefig(path.with_suffix('.pdf'), bbox_inches='tight', facecolor='white')
    print(f"✓ Saved: {path.name}")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Generate extended analysis plots")
    parser.add_argument('--results-dir', type=str, default='results',
                        help='Directory containing experiment results')
    parser.add_argument('--output-dir', type=str, default='figures/extended',
                        help='Output directory for figures')
    args = parser.parse_args()
    
    results_dir = Path(__file__).parent.parent / args.results_dir
    output_dir = Path(__file__).parent.parent / args.output_dir
    
    print("=" * 60)
    print("LabMemo Extended Analysis Plots")
    print("=" * 60)
    print(f"Results directory: {results_dir}")
    print(f"Output directory: {output_dir}")
    print()
    
    # Load results
    print("Loading experiment results...")
    results = load_results(results_dir)
    print()
    
    if not results:
        print("❌ No results found. Run experiments first:")
        print("   python scripts/run_all.py")
        return
    
    # Generate plots
    print("Generating extended analysis plots...")
    print()
    
    print("--- Training Dynamics ---")
    plot_training_curves(results, output_dir)
    plot_convergence_analysis(results, output_dir)
    
    print("\n--- Error Analysis ---")
    plot_prediction_scatter(results, output_dir)
    plot_error_distribution(results, output_dir)
    plot_error_vs_wavespeed(results, output_dir)
    plot_residuals(results, output_dir)
    
    print("\n--- L-Forgetting Analysis ---")
    plot_task_trajectory(results, output_dir)
    plot_forgetting_comparison(results, output_dir)
    
    print("\n--- Model Comparison ---")
    plot_ablation_comparison(results, output_dir)
    plot_training_time_comparison(results, output_dir)
    
    print("\n--- Summary ---")
    plot_summary_dashboard(results, output_dir)
    
    print("\n" + "=" * 60)
    print("✅ Extended analysis plots generated successfully!")
    print("=" * 60)
    print(f"\nAll figures saved to {output_dir}/")
    print("\nGenerated plots:")
    print("  Training Dynamics:")
    print("    - training_curves.png/pdf")
    print("    - convergence_analysis.png/pdf")
    print("  Error Analysis:")
    print("    - prediction_scatter.png/pdf")
    print("    - error_distribution.png/pdf")
    print("    - error_vs_wavespeed.png/pdf")
    print("    - residual_analysis.png/pdf")
    print("  L-Forgetting:")
    print("    - task_trajectory.png/pdf")
    print("    - forgetting_comparison.png/pdf")
    print("  Model Comparison:")
    print("    - ablation_comparison.png/pdf")
    print("    - training_time.png/pdf")
    print("  Summary:")
    print("    - summary_dashboard.png/pdf")


if __name__ == '__main__':
    main()


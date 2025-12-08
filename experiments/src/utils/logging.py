"""
Comprehensive logging and result saving utilities for LabMemo experiments.

This module provides functions to save:
- Training history (epoch-by-epoch metrics)
- Predictions and targets (raw arrays)
- Model checkpoints (.pt files)
- Config snapshots (YAML copy)
- JSON summaries (human-readable)
- Timestamps and metadata
"""

import json
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional, Union
import shutil


class ExperimentLogger:
    """
    Comprehensive experiment logger that saves all relevant results.
    
    Usage:
        logger = ExperimentLogger("l_concept", base_dir="results")
        logger.log_config(config)
        logger.log_training_history(history)
        logger.log_predictions(predictions, targets, split="interp")
        logger.save_model(model, "best_model.pt")
        logger.log_metrics({"error": 4.01, "target": 5.0})
        logger.finalize()
    """
    
    def __init__(
        self,
        experiment_name: str,
        base_dir: Union[str, Path] = "results",
        use_timestamp: bool = True
    ):
        """
        Initialize experiment logger.
        
        Args:
            experiment_name: Name of experiment (e.g., "l_concept", "l_forgetting")
            base_dir: Base directory for results
            use_timestamp: Whether to create timestamped subdirectory
        """
        self.experiment_name = experiment_name
        self.base_dir = Path(base_dir)
        self.use_timestamp = use_timestamp
        
        # Create experiment directory
        self.start_time = datetime.now()
        self.timestamp_str = self.start_time.strftime("%Y%m%d_%H%M%S")
        
        if use_timestamp:
            self.exp_dir = self.base_dir / experiment_name / self.timestamp_str
        else:
            self.exp_dir = self.base_dir / experiment_name
        
        self.exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectories
        self.checkpoints_dir = self.exp_dir / "checkpoints"
        self.checkpoints_dir.mkdir(exist_ok=True)
        
        self.predictions_dir = self.exp_dir / "predictions"
        self.predictions_dir.mkdir(exist_ok=True)
        
        # Initialize metadata
        self.metadata = {
            "experiment_name": experiment_name,
            "start_time": self.start_time.isoformat(),
            "end_time": None,
            "duration_seconds": None,
            "status": "running"
        }
        
        # Storage for collected data
        self.metrics = {}
        self.training_history = {}
        
        print(f"📁 Experiment directory: {self.exp_dir}")
    
    def log_config(self, config: Dict[str, Any], filename: str = "config.yaml"):
        """Save configuration snapshot."""
        config_path = self.exp_dir / filename
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
        print(f"💾 Config saved: {config_path}")
    
    def log_training_history(
        self,
        history: Dict[str, list],
        name: str = "training"
    ):
        """
        Save training history (epoch-by-epoch metrics).
        
        Args:
            history: Dict with keys like 'train_loss', 'val_loss', 'val_metric'
            name: Name prefix for the history (e.g., "training", "task_A")
        """
        self.training_history[name] = history
        
        # Save as numpy arrays
        np.savez(
            self.exp_dir / f"{name}_history.npz",
            **{k: np.array(v) for k, v in history.items()}
        )
        
        # Also save as JSON for readability
        json_history = {k: [float(x) for x in v] for k, v in history.items()}
        with open(self.exp_dir / f"{name}_history.json", 'w') as f:
            json.dump(json_history, f, indent=2)
        
        print(f"📈 Training history saved: {name} ({len(history.get('train_loss', []))} epochs)")
    
    def log_predictions(
        self,
        predictions: np.ndarray,
        targets: np.ndarray,
        split: str = "test",
        extra_data: Optional[Dict[str, np.ndarray]] = None
    ):
        """
        Save predictions and targets for later analysis.
        
        Args:
            predictions: Model predictions
            targets: Ground truth values
            split: Name of data split (e.g., "train", "test", "interp", "extrap_low")
            extra_data: Additional arrays to save (e.g., input features, wave speeds)
        """
        save_dict = {
            "predictions": predictions,
            "targets": targets
        }
        if extra_data:
            save_dict.update(extra_data)
        
        np.savez(
            self.predictions_dir / f"{split}_predictions.npz",
            **save_dict
        )
        print(f"🎯 Predictions saved: {split} ({len(predictions)} samples)")
    
    def save_model(
        self,
        model: torch.nn.Module,
        filename: str = "best_model.pt",
        optimizer: Optional[torch.optim.Optimizer] = None,
        epoch: Optional[int] = None,
        extra_info: Optional[Dict] = None
    ):
        """
        Save model checkpoint.
        
        Args:
            model: PyTorch model
            filename: Checkpoint filename
            optimizer: Optional optimizer state
            epoch: Optional epoch number
            extra_info: Optional additional info to save
        """
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_class": model.__class__.__name__,
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        if epoch is not None:
            checkpoint["epoch"] = epoch
        if extra_info is not None:
            checkpoint["extra_info"] = extra_info
        
        save_path = self.checkpoints_dir / filename
        torch.save(checkpoint, save_path)
        print(f"🏋️ Model saved: {save_path}")
    
    def log_metrics(
        self,
        metrics: Dict[str, Any],
        category: str = "main"
    ):
        """
        Log evaluation metrics.
        
        Args:
            metrics: Dictionary of metric name -> value
            category: Category for grouping metrics (e.g., "interp", "extrap", "task_A")
        """
        if category not in self.metrics:
            self.metrics[category] = {}
        self.metrics[category].update(metrics)
    
    def log_message(self, message: str):
        """Log a message with timestamp to the log file."""
        log_path = self.exp_dir / "experiment.log"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(log_path, 'a') as f:
            f.write(f"[{timestamp}] {message}\n")
    
    def finalize(self, status: str = "completed"):
        """
        Finalize experiment and save summary.
        
        Args:
            status: Final status ("completed", "failed", "interrupted")
        """
        self.end_time = datetime.now()
        duration = (self.end_time - self.start_time).total_seconds()
        
        # Update metadata
        self.metadata["end_time"] = self.end_time.isoformat()
        self.metadata["duration_seconds"] = duration
        self.metadata["status"] = status
        
        # Create comprehensive summary
        summary = {
            "metadata": self.metadata,
            "metrics": self.metrics,
            "training_epochs": {
                name: len(hist.get('train_loss', []))
                for name, hist in self.training_history.items()
            }
        }
        
        # Save summary as JSON
        with open(self.exp_dir / "summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Save metrics as flat npz for backward compatibility
        flat_metrics = {}
        for category, category_metrics in self.metrics.items():
            for name, value in category_metrics.items():
                key = f"{category}_{name}" if category != "main" else name
                if isinstance(value, (int, float, np.number)):
                    flat_metrics[key] = value
        
        if flat_metrics:
            np.savez(self.exp_dir / "results.npz", **flat_metrics)
        
        # Create symlink to latest run (for convenience)
        latest_link = self.base_dir / self.experiment_name / "latest"
        if latest_link.exists() or latest_link.is_symlink():
            latest_link.unlink()
        if self.use_timestamp:
            latest_link.symlink_to(self.timestamp_str)
        
        print(f"\n✅ Experiment finalized!")
        print(f"   Duration: {duration:.1f}s")
        print(f"   Results: {self.exp_dir}")
        print(f"   Summary: {self.exp_dir / 'summary.json'}")
        
        return summary


def load_experiment(exp_dir: Union[str, Path]) -> Dict[str, Any]:
    """
    Load experiment results from directory.
    
    Args:
        exp_dir: Path to experiment directory
        
    Returns:
        Dictionary with summary, history, predictions, etc.
    """
    exp_dir = Path(exp_dir)
    results = {}
    
    # Load summary
    summary_path = exp_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            results["summary"] = json.load(f)
    
    # Load config
    config_path = exp_dir / "config.yaml"
    if config_path.exists():
        with open(config_path) as f:
            results["config"] = yaml.safe_load(f)
    
    # Load training histories
    results["histories"] = {}
    for hist_file in exp_dir.glob("*_history.npz"):
        name = hist_file.stem.replace("_history", "")
        results["histories"][name] = dict(np.load(hist_file))
    
    # Load predictions
    results["predictions"] = {}
    pred_dir = exp_dir / "predictions"
    if pred_dir.exists():
        for pred_file in pred_dir.glob("*_predictions.npz"):
            name = pred_file.stem.replace("_predictions", "")
            results["predictions"][name] = dict(np.load(pred_file))
    
    # Load legacy results.npz if exists
    results_path = exp_dir / "results.npz"
    if results_path.exists():
        results["metrics"] = dict(np.load(results_path))
    
    return results


def get_latest_experiment(experiment_name: str, base_dir: str = "results") -> Optional[Path]:
    """Get path to latest experiment run."""
    latest_link = Path(base_dir) / experiment_name / "latest"
    if latest_link.exists():
        return latest_link.resolve()
    return None


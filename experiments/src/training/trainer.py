"""
Generic training loop for LabMemo experiments.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Optional, Dict, Callable
from tqdm import tqdm
import numpy as np


class Trainer:
    """Generic trainer for regression and classification."""
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        criterion: nn.Module,
        device: str = 'cpu',
        ewc: Optional['EWC'] = None
    ):
        """
        Args:
            model: PyTorch model
            optimizer: Optimizer
            criterion: Loss function
            device: 'cpu', 'cuda', or 'mps'
            ewc: Optional EWC regularizer
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = device
        self.ewc = ewc
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_metric': []
        }
    
    def train_epoch(
        self,
        dataloader: DataLoader,
        ewc_lambda: float = 0.0
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            # Add EWC penalty if enabled
            if self.ewc is not None and ewc_lambda > 0:
                ewc_loss = self.ewc.penalty(self.model)
                loss = loss + ewc_lambda * ewc_loss
            
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / n_batches
    
    @torch.no_grad()
    def evaluate(
        self,
        dataloader: DataLoader,
        return_predictions: bool = False
    ) -> Dict:
        """Evaluate model on a dataset."""
        self.model.eval()
        
        all_preds = []
        all_targets = []
        total_loss = 0.0
        n_batches = 0
        
        for batch_x, batch_y in dataloader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            outputs = self.model(batch_x)
            loss = self.criterion(outputs, batch_y)
            
            total_loss += loss.item()
            n_batches += 1
            
            all_preds.append(outputs.cpu())
            all_targets.append(batch_y.cpu())
        
        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)
        
        result = {
            'loss': total_loss / n_batches,
            'n_samples': len(targets)
        }
        
        # Compute metrics based on task type
        if preds.shape[-1] == 1:
            # Regression
            preds = preds.squeeze()
            targets = targets.squeeze()
            mse = ((preds - targets) ** 2).mean().item()
            result['mse'] = mse
            result['rmse'] = np.sqrt(mse)
            
            # Relative error
            rel_errors = (torch.abs(preds - targets) / torch.abs(targets)).numpy()
            result['mean_rel_error'] = rel_errors.mean()
            result['std_rel_error'] = rel_errors.std()
        else:
            # Classification
            pred_classes = preds.argmax(dim=1)
            targets = targets.squeeze()
            accuracy = (pred_classes == targets).float().mean().item()
            result['accuracy'] = accuracy
        
        if return_predictions:
            result['predictions'] = preds
            result['targets'] = targets
        
        return result
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: int = 100,
        ewc_lambda: float = 0.0,
        early_stopping_patience: int = 0,
        verbose: bool = True
    ) -> Dict:
        """
        Full training loop.
        
        Args:
            train_loader: Training data
            val_loader: Validation data (optional)
            epochs: Number of epochs
            ewc_lambda: EWC regularization strength
            early_stopping_patience: Stop if no improvement for N epochs (0 = disabled)
            verbose: Print progress
            
        Returns:
            Training history
        """
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        iterator = tqdm(range(epochs), desc="Training") if verbose else range(epochs)
        
        for epoch in iterator:
            # Train
            train_loss = self.train_epoch(train_loader, ewc_lambda)
            self.history['train_loss'].append(train_loss)
            
            # Validate
            if val_loader is not None:
                val_result = self.evaluate(val_loader)
                val_loss = val_result['loss']
                self.history['val_loss'].append(val_loss)
                
                # Track metric
                if 'accuracy' in val_result:
                    self.history['val_metric'].append(val_result['accuracy'])
                else:
                    self.history['val_metric'].append(-val_result['mse'])  # Higher is better
                
                # Early stopping
                if early_stopping_patience > 0:
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                        best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            if verbose:
                                print(f"\nEarly stopping at epoch {epoch + 1}")
                            break
                
                if verbose:
                    metric_str = f"val_loss: {val_loss:.4f}"
                    if 'accuracy' in val_result:
                        metric_str += f", val_acc: {val_result['accuracy']:.4f}"
                    iterator.set_postfix_str(f"loss: {train_loss:.4f}, {metric_str}")
            else:
                if verbose:
                    iterator.set_postfix_str(f"loss: {train_loss:.4f}")
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        return self.history


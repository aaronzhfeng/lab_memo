"""
Elastic Weight Consolidation (EWC) for preventing catastrophic forgetting.

Based on: Kirkpatrick et al. (2017) "Overcoming catastrophic forgetting in neural networks"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from typing import Dict, List, Optional
from copy import deepcopy


class EWC:
    """
    Elastic Weight Consolidation.
    
    Maintains a running estimate of parameter importance (Fisher information)
    and penalizes changes to important parameters.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = 'cpu'
    ):
        """
        Args:
            model: The model to protect
            device: 'cpu', 'cuda', or 'mps'
        """
        self.model = model
        self.device = device
        
        # Storage for Fisher matrices and optimal parameters
        self.fisher: Dict[str, torch.Tensor] = {}
        self.optimal_params: Dict[str, torch.Tensor] = {}
        
        # Track number of tasks consolidated
        self.n_tasks = 0
    
    def compute_fisher(
        self,
        dataloader: DataLoader,
        n_samples: Optional[int] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Compute diagonal Fisher information matrix.
        
        Uses the empirical Fisher: E[∇log p(y|x,θ)²]
        
        Args:
            dataloader: Data to compute Fisher on
            n_samples: Max samples to use (None = all)
            
        Returns:
            Dictionary mapping parameter names to Fisher values
        """
        self.model.eval()
        
        fisher = {name: torch.zeros_like(param) 
                  for name, param in self.model.named_parameters()
                  if param.requires_grad}
        
        count = 0
        for batch_x, batch_y in dataloader:
            if n_samples is not None and count >= n_samples:
                break
            
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            self.model.zero_grad()
            
            # Forward pass
            outputs = self.model(batch_x)
            
            # Compute log-likelihood gradient for each sample
            # For classification: use log_softmax
            if outputs.shape[-1] > 1:
                log_probs = F.log_softmax(outputs, dim=1)
                
                for i in range(len(batch_y)):
                    self.model.zero_grad()
                    log_prob = log_probs[i, batch_y[i]]
                    log_prob.backward(retain_graph=True)
                    
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            fisher[name] += param.grad.data ** 2
                    
                    count += 1
                    if n_samples is not None and count >= n_samples:
                        break
            else:
                # For regression: use MSE gradient as proxy
                for i in range(len(batch_y)):
                    self.model.zero_grad()
                    mse = (outputs[i] - batch_y[i]) ** 2
                    mse.backward(retain_graph=True)
                    
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            fisher[name] += param.grad.data ** 2
                    
                    count += 1
                    if n_samples is not None and count >= n_samples:
                        break
        
        # Normalize by number of samples
        for name in fisher:
            fisher[name] /= count
        
        return fisher
    
    def consolidate(
        self,
        dataloader: DataLoader,
        n_samples: Optional[int] = None
    ):
        """
        Consolidate current task into EWC memory.
        
        Should be called after training on each task.
        
        Args:
            dataloader: Training data for current task
            n_samples: Max samples for Fisher computation
        """
        # Compute Fisher for current task
        new_fisher = self.compute_fisher(dataloader, n_samples)
        
        # Store optimal parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                if self.n_tasks == 0:
                    # First task: just store
                    self.fisher[name] = new_fisher[name].clone()
                    self.optimal_params[name] = param.data.clone()
                else:
                    # Subsequent tasks: accumulate Fisher (additive memory)
                    self.fisher[name] += new_fisher[name]
                    # Update optimal params to current (could also average)
                    self.optimal_params[name] = param.data.clone()
        
        self.n_tasks += 1
    
    def penalty(self, model: nn.Module) -> torch.Tensor:
        """
        Compute EWC penalty: (λ/2) Σᵢ Fᵢ(θᵢ - θ*ᵢ)²
        
        Args:
            model: Model with current parameters
            
        Returns:
            Scalar penalty term (without λ factor - apply externally)
        """
        if self.n_tasks == 0:
            return torch.tensor(0.0, device=self.device)
        
        penalty = torch.tensor(0.0, device=self.device)
        
        for name, param in model.named_parameters():
            if name in self.fisher and param.requires_grad:
                penalty += torch.sum(
                    self.fisher[name] * (param - self.optimal_params[name]) ** 2
                )
        
        return 0.5 * penalty
    
    def reset(self):
        """Clear all stored Fisher matrices and parameters."""
        self.fisher = {}
        self.optimal_params = {}
        self.n_tasks = 0


if __name__ == "__main__":
    # Quick test
    import sys
    sys.path.append('..')
    from models import MLPClassifier
    
    # Create dummy model and data
    model = MLPClassifier(input_dim=100, n_classes=5, hidden_dims=[64, 32])
    
    # Dummy dataloader
    X = torch.randn(50, 100)
    y = torch.randint(0, 5, (50,))
    dataset = torch.utils.data.TensorDataset(X, y)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16)
    
    # Test EWC
    ewc = EWC(model)
    
    # Consolidate task
    ewc.consolidate(loader)
    print(f"Consolidated {ewc.n_tasks} task(s)")
    
    # Compute penalty
    penalty = ewc.penalty(model)
    print(f"EWC penalty (should be ~0): {penalty.item():.6f}")
    
    # Perturb model and check penalty increases
    for param in model.parameters():
        param.data += torch.randn_like(param) * 0.1
    
    penalty = ewc.penalty(model)
    print(f"EWC penalty after perturbation: {penalty.item():.6f}")


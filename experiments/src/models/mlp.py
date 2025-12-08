"""
MLP Neural Operator for wave speed identification.
"""

import torch
import torch.nn as nn
from typing import List, Optional


class MLP(nn.Module):
    """Generic MLP with configurable layers."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = 'relu',
        dropout: float = 0.0
    ):
        """
        Args:
            input_dim: Input feature dimension
            hidden_dims: List of hidden layer dimensions
            output_dim: Output dimension
            activation: Activation function ('relu', 'gelu', 'tanh')
            dropout: Dropout probability (0 = no dropout)
        """
        super().__init__()
        
        # Activation
        if activation == 'relu':
            act_fn = nn.ReLU
        elif activation == 'gelu':
            act_fn = nn.GELU
        elif activation == 'tanh':
            act_fn = nn.Tanh
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(act_fn())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization for linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class MLPRegressor(MLP):
    """MLP for regression (e.g., predicting wave speed c)."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [1024, 512, 256],
        activation: str = 'relu',
        dropout: float = 0.0
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=1,
            activation=activation,
            dropout=dropout
        )


class MLPClassifier(MLP):
    """MLP for classification (e.g., wave speed classes)."""
    
    def __init__(
        self,
        input_dim: int,
        n_classes: int,
        hidden_dims: List[int] = [1024, 512, 256],
        activation: str = 'relu',
        dropout: float = 0.0
    ):
        super().__init__(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            output_dim=n_classes,
            activation=activation,
            dropout=dropout
        )
        self.n_classes = n_classes


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters in a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    input_dim = 128 * 20  # nx * nt
    
    # Regression model
    reg_model = MLPRegressor(input_dim=input_dim)
    print(f"Regressor parameters: {count_parameters(reg_model):,}")
    
    x = torch.randn(16, input_dim)
    y = reg_model(x)
    print(f"Regressor output shape: {y.shape}")
    
    # Classification model
    clf_model = MLPClassifier(input_dim=input_dim, n_classes=5)
    print(f"\nClassifier parameters: {count_parameters(clf_model):,}")
    
    y = clf_model(x)
    print(f"Classifier output shape: {y.shape}")


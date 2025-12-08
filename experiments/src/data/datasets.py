"""
PyTorch datasets for L-Concept and L-Forgetting experiments.
"""

import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Tuple, List, Optional


class LConceptDataset(Dataset):
    """Dataset for L-Concept (wave speed regression)."""
    
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray
    ):
        """
        Args:
            X: Input features of shape (n_samples, input_dim)
            y: Target c values of shape (n_samples,)
        """
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).float().unsqueeze(1)  # (n, 1)
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class LForgettingDataset(Dataset):
    """Dataset for L-Forgetting (wave speed classification with damping)."""
    
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_boundaries: List[float]
    ):
        """
        Args:
            X: Input features of shape (n_samples, input_dim)
            y: Target c values of shape (n_samples,)
            class_boundaries: Boundaries for discretizing c into classes
                              e.g., [1.0, 1.8, 2.6, 3.4, 4.2, 5.0] for 5 classes
        """
        self.X = torch.from_numpy(X).float()
        
        # Convert c values to class labels
        labels = self._discretize(y, class_boundaries)
        self.y = torch.from_numpy(labels).long()
        self.c_values = torch.from_numpy(y).float()  # Keep original for reference
        
        self.class_boundaries = class_boundaries
        self.n_classes = len(class_boundaries) - 1
    
    def _discretize(
        self,
        c_values: np.ndarray,
        boundaries: List[float]
    ) -> np.ndarray:
        """Convert continuous c values to discrete class labels."""
        labels = np.zeros(len(c_values), dtype=np.int64)
        
        for i, c in enumerate(c_values):
            for k in range(len(boundaries) - 1):
                if boundaries[k] <= c < boundaries[k + 1]:
                    labels[i] = k
                    break
            else:
                # Handle edge case: c == upper bound
                labels[i] = len(boundaries) - 2
        
        return labels
    
    def __len__(self) -> int:
        return len(self.X)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


def create_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 16,
    val_split: float = 0.0,
    classification: bool = False,
    class_boundaries: Optional[List[float]] = None,
    seed: int = 42
) -> dict:
    """
    Create train/val/test data loaders.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        batch_size: Batch size
        val_split: Fraction for validation (0 = no validation set)
        classification: If True, use LForgettingDataset
        class_boundaries: Required if classification=True
        seed: Random seed for validation split
        
    Returns:
        Dictionary with 'train', 'val' (optional), 'test' DataLoaders
    """
    from torch.utils.data import DataLoader
    
    loaders = {}
    
    # Create datasets
    if classification:
        assert class_boundaries is not None
        DatasetClass = lambda X, y: LForgettingDataset(X, y, class_boundaries)
    else:
        DatasetClass = LConceptDataset
    
    # Validation split
    if val_split > 0:
        np.random.seed(seed)
        n = len(X_train)
        n_val = int(n * val_split)
        indices = np.random.permutation(n)
        
        val_idx = indices[:n_val]
        train_idx = indices[n_val:]
        
        train_dataset = DatasetClass(X_train[train_idx], y_train[train_idx])
        val_dataset = DatasetClass(X_train[val_idx], y_train[val_idx])
        
        loaders['train'] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        loaders['val'] = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    else:
        train_dataset = DatasetClass(X_train, y_train)
        loaders['train'] = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    test_dataset = DatasetClass(X_test, y_test)
    loaders['test'] = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return loaders


"""
Physics-Informed Features + Small MLP baseline.

This ablation shows that hand-crafted physics features underperform
the data-driven approach of the full MLP neural operator.

Features extracted:
1. Maximum amplitude
2. Energy proxy (mean of u² + (du/dx)²)
3. Dominant spatial frequency
4. Damping slope estimate
"""

import numpy as np
import torch
import torch.nn as nn
from typing import Tuple


def extract_physics_features(U: np.ndarray, dx: float = 1.0/127) -> np.ndarray:
    """
    Extract hand-crafted physics features from wave field.
    
    Args:
        U: Wave field of shape (nt, nx)
        dx: Spatial grid spacing
        
    Returns:
        features: Array of shape (4,)
    """
    # 1. Maximum amplitude
    A_max = np.abs(U).max()
    
    # 2. Energy proxy: mean of u² + (du/dx)²
    du_dx = np.diff(U, axis=1) / dx  # Shape: (nt, nx-1)
    # Pad to match U shape
    u_truncated = U[:, :-1]
    energy = np.mean(u_truncated**2 + du_dx**2)
    
    # 3. Dominant spatial frequency at final time step
    final_state = U[-1, :]
    spectrum = np.abs(np.fft.fft(final_state))
    # Exclude DC component, look at first half (positive frequencies)
    n = len(spectrum)
    spectrum_pos = spectrum[1:n//2]
    dom_freq_idx = np.argmax(spectrum_pos) + 1  # +1 because we excluded DC
    
    # 4. Damping estimate: fit log|u| vs t at center point
    center_idx = U.shape[1] // 2
    center_trace = U[:, center_idx]
    
    # Avoid log of zero
    abs_trace = np.abs(center_trace) + 1e-10
    log_trace = np.log(abs_trace)
    
    # Time points
    nt = U.shape[0]
    t = np.linspace(0, 1, nt)
    
    # Linear fit: log|u| = slope * t + intercept
    # slope ≈ -γ for damped wave
    try:
        slope, _ = np.polyfit(t, log_trace, 1)
    except:
        slope = 0.0
    
    return np.array([A_max, energy, float(dom_freq_idx), slope], dtype=np.float32)


def extract_physics_features_batch(X: np.ndarray, nt: int = 20, nx: int = 128) -> np.ndarray:
    """
    Extract physics features from a batch of samples.
    
    Args:
        X: Flattened input of shape (n_samples, nt * nx)
        nt: Number of time steps
        nx: Number of spatial points
        
    Returns:
        features: Array of shape (n_samples, 4)
    """
    n_samples = X.shape[0]
    features = np.zeros((n_samples, 4), dtype=np.float32)
    
    dx = 1.0 / (nx - 1)
    
    for i in range(n_samples):
        # Reshape to (nt, nx)
        U = X[i].reshape(nt, nx)
        features[i] = extract_physics_features(U, dx)
    
    return features


class PhysicsFeatureExtractor:
    """
    Wrapper for physics feature extraction with normalization.
    """
    
    def __init__(self, nt: int = 20, nx: int = 128):
        self.nt = nt
        self.nx = nx
        self.mean = None
        self.std = None
    
    def fit(self, X: np.ndarray):
        """Compute normalization statistics from training data."""
        features = extract_physics_features_batch(X, self.nt, self.nx)
        self.mean = features.mean(axis=0)
        self.std = features.std(axis=0)
        # Avoid division by zero
        self.std[self.std < 1e-8] = 1.0
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Extract and normalize features."""
        features = extract_physics_features_batch(X, self.nt, self.nx)
        if self.mean is not None:
            features = (features - self.mean) / self.std
        return features
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit and transform in one step."""
        self.fit(X)
        return self.transform(X)


class PhysicsInformedMLP(nn.Module):
    """
    Small MLP that operates on hand-crafted physics features.
    
    This is expected to underperform the full MLP because:
    1. Information is lost in feature extraction
    2. Features may not capture all relevant physics
    3. Small network capacity
    """
    
    def __init__(
        self,
        feature_dim: int = 4,
        hidden_dims: list = [32, 16],
        output_dim: int = 1
    ):
        """
        Args:
            feature_dim: Number of physics features (default 4)
            hidden_dims: Hidden layer dimensions
            output_dim: Output dimension (1 for regression)
        """
        super().__init__()
        
        layers = []
        prev_dim = feature_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        """Xavier initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Physics features of shape (batch, feature_dim)
            
        Returns:
            Predictions of shape (batch, output_dim)
        """
        return self.network(x)


class PhysicsInformedDataset(torch.utils.data.Dataset):
    """Dataset wrapper that applies physics feature extraction."""
    
    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        extractor: PhysicsFeatureExtractor
    ):
        """
        Args:
            X: Raw flattened wave fields (n_samples, nt*nx)
            y: Target values (n_samples,)
            extractor: Fitted PhysicsFeatureExtractor
        """
        features = extractor.transform(X)
        self.X = torch.from_numpy(features).float()
        self.y = torch.from_numpy(y).float().unsqueeze(1)
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    print("Testing physics feature extraction...")
    
    # Generate dummy wave data
    nt, nx = 20, 128
    n_samples = 10
    
    X = np.random.randn(n_samples, nt * nx).astype(np.float32)
    y = np.random.uniform(1, 5, n_samples).astype(np.float32)
    
    # Extract features
    extractor = PhysicsFeatureExtractor(nt=nt, nx=nx)
    features = extractor.fit_transform(X)
    print(f"Feature shape: {features.shape}")
    print(f"Feature names: [A_max, energy, dom_freq, slope]")
    print(f"Sample features: {features[0]}")
    
    # Test model
    model = PhysicsInformedMLP(feature_dim=4, hidden_dims=[32, 16])
    print(f"\nPhysics MLP parameters: {count_parameters(model):,}")
    
    # Test forward pass
    x_tensor = torch.from_numpy(features)
    out = model(x_tensor)
    print(f"Output shape: {out.shape}")


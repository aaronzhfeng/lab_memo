"""
Analytic solution generator for the 1D damped wave equation.

PDE: ∂²u/∂t² + 2γ ∂u/∂t = c² ∂²u/∂x²

Domain: x ∈ [0, 1]
Boundary: u(0,t) = u(1,t) = 0 (Dirichlet)
Initial: u(x,0) = sin(πx), ∂u/∂t(x,0) = 0

Analytic solution:
    u(x,t) = e^(-γt) sin(πx) cos(ωt)
    where ω = √(c²π² - γ²)

For undamped case (γ=0):
    u(x,t) = sin(πx) cos(cπt)
"""

import numpy as np
from typing import Tuple, Optional


class WaveEquationGenerator:
    """Generate wave equation solutions with analytic formula."""
    
    def __init__(
        self,
        nx: int = 128,
        nt: int = 20,
        t_max: float = 1.0
    ):
        """
        Args:
            nx: Number of spatial grid points
            nt: Number of time steps
            t_max: Maximum time
        """
        self.nx = nx
        self.nt = nt
        self.t_max = t_max
        
        # Create grids
        self.x = np.linspace(0, 1, nx)
        self.t = np.linspace(0, t_max, nt)
        self.dx = 1.0 / (nx - 1)
        self.dt = t_max / (nt - 1)
        
        # Precompute sin(πx) for efficiency
        self._sin_pi_x = np.sin(np.pi * self.x)
    
    def generate_sample(
        self,
        c: float,
        gamma: float = 0.0
    ) -> np.ndarray:
        """
        Generate a single wave equation solution.
        
        Args:
            c: Wave speed
            gamma: Damping coefficient (0 for undamped)
            
        Returns:
            U: Solution tensor of shape (nt, nx)
        """
        # Compute angular frequency
        omega_sq = c**2 * np.pi**2 - gamma**2
        
        if omega_sq < 0:
            raise ValueError(
                f"Invalid parameters: c²π² - γ² = {omega_sq} < 0. "
                f"Need c > γ/π for oscillatory solution."
            )
        
        omega = np.sqrt(omega_sq)
        
        # Generate solution: u(x,t) = e^(-γt) sin(πx) cos(ωt)
        U = np.zeros((self.nt, self.nx))
        
        for k, t_k in enumerate(self.t):
            damping = np.exp(-gamma * t_k)
            temporal = np.cos(omega * t_k)
            U[k, :] = damping * temporal * self._sin_pi_x
        
        return U
    
    def generate_dataset(
        self,
        n_samples: int,
        c_range: Tuple[float, float],
        gamma: float = 0.0,
        normalize: bool = True,
        seed: Optional[int] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a dataset of wave equation solutions.
        
        Args:
            n_samples: Number of samples
            c_range: (c_min, c_max) for uniform sampling
            gamma: Damping coefficient (same for all samples)
            normalize: Whether to normalize each sample
            seed: Random seed
            
        Returns:
            X: Input tensor of shape (n_samples, nt * nx)
            y: Target values of shape (n_samples,) containing c values
        """
        if seed is not None:
            np.random.seed(seed)
        
        c_min, c_max = c_range
        c_values = np.random.uniform(c_min, c_max, n_samples)
        
        X = np.zeros((n_samples, self.nt * self.nx))
        
        for i, c in enumerate(c_values):
            U = self.generate_sample(c, gamma)
            flat = U.flatten()
            
            if normalize:
                # Per-sample normalization
                mean = flat.mean()
                std = flat.std()
                if std > 1e-8:
                    flat = (flat - mean) / std
                else:
                    flat = flat - mean
            
            X[i] = flat
        
        return X.astype(np.float32), c_values.astype(np.float32)
    
    def get_grid_shape(self) -> Tuple[int, int]:
        """Return (nt, nx) grid shape."""
        return (self.nt, self.nx)
    
    def get_input_dim(self) -> int:
        """Return flattened input dimension."""
        return self.nt * self.nx


if __name__ == "__main__":
    # Quick test
    gen = WaveEquationGenerator(nx=128, nt=20)
    
    # Generate a single sample
    U = gen.generate_sample(c=2.0, gamma=0.0)
    print(f"Single sample shape: {U.shape}")
    print(f"Value range: [{U.min():.4f}, {U.max():.4f}]")
    
    # Generate dataset
    X, y = gen.generate_dataset(n_samples=50, c_range=(1.0, 5.0))
    print(f"\nDataset shapes: X={X.shape}, y={y.shape}")
    print(f"c values range: [{y.min():.2f}, {y.max():.2f}]")


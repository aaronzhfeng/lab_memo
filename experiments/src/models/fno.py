"""
Fourier Neural Operator (FNO) for wave speed identification.

Based on: Li et al. (2021) "Fourier Neural Operator for Parametric PDEs"

This is an ablation baseline expected to underperform the simple MLP
due to the limited data regime (50 samples).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class SpectralConv2d(nn.Module):
    """
    2D Fourier layer: performs spectral convolution in Fourier space.
    
    Learns a linear transformation of truncated Fourier modes.
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_t: int,
        modes_x: int
    ):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            modes_t: Number of Fourier modes to keep in time dimension
            modes_x: Number of Fourier modes to keep in space dimension
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_t = modes_t
        self.modes_x = modes_x
        
        # Scale factor for initialization
        scale = 1 / (in_channels * out_channels)
        
        # Complex-valued weights for Fourier space multiplication
        # We need weights for 4 quadrants due to rfft2
        self.weights1 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes_t, modes_x, dtype=torch.cfloat)
        )
        self.weights2 = nn.Parameter(
            scale * torch.rand(in_channels, out_channels, modes_t, modes_x, dtype=torch.cfloat)
        )
    
    def compl_mul2d(self, x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Complex multiplication in Fourier space."""
        # x: (batch, in_channels, t, x)
        # weights: (in_channels, out_channels, t, x)
        return torch.einsum("bcti,coti->boti", x, weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch, channels, t, x)
            
        Returns:
            Output tensor of same shape
        """
        batch_size = x.shape[0]
        
        # Compute 2D FFT
        x_ft = torch.fft.rfft2(x)
        
        # Prepare output in Fourier space
        out_ft = torch.zeros(
            batch_size, self.out_channels,
            x.size(-2), x.size(-1) // 2 + 1,
            dtype=torch.cfloat, device=x.device
        )
        
        # Multiply relevant Fourier modes
        # Upper half (positive frequencies in time)
        out_ft[:, :, :self.modes_t, :self.modes_x] = self.compl_mul2d(
            x_ft[:, :, :self.modes_t, :self.modes_x], self.weights1
        )
        
        # Lower half (negative frequencies in time, wrapped around)
        out_ft[:, :, -self.modes_t:, :self.modes_x] = self.compl_mul2d(
            x_ft[:, :, -self.modes_t:, :self.modes_x], self.weights2
        )
        
        # Inverse FFT back to physical space
        x = torch.fft.irfft2(out_ft, s=(x.size(-2), x.size(-1)))
        
        return x


class FNO2d(nn.Module):
    """
    2D Fourier Neural Operator for wave speed regression.
    
    Architecture:
    1. Lift input to hidden channels
    2. Apply N Fourier layers (spectral conv + residual + activation)
    3. Global pooling + projection to scalar output
    """
    
    def __init__(
        self,
        modes_t: int = 12,
        modes_x: int = 12,
        hidden_channels: int = 32,
        n_layers: int = 4,
        input_shape: tuple = (20, 128)  # (nt, nx)
    ):
        """
        Args:
            modes_t: Fourier modes in time dimension
            modes_x: Fourier modes in space dimension
            hidden_channels: Hidden channel dimension
            n_layers: Number of Fourier layers
            input_shape: (nt, nx) shape of input field
        """
        super().__init__()
        
        self.modes_t = modes_t
        self.modes_x = modes_x
        self.hidden_channels = hidden_channels
        self.n_layers = n_layers
        self.input_shape = input_shape
        
        # Lifting layer: 1 channel -> hidden_channels
        self.lift = nn.Linear(1, hidden_channels)
        
        # Fourier layers
        self.spectral_convs = nn.ModuleList([
            SpectralConv2d(hidden_channels, hidden_channels, modes_t, modes_x)
            for _ in range(n_layers)
        ])
        
        # Bypass convolutions (local, in physical space)
        self.bypass_convs = nn.ModuleList([
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=1)
            for _ in range(n_layers)
        ])
        
        # Output projection
        self.proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_channels, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Flattened input of shape (batch, nt * nx)
            
        Returns:
            Scalar prediction of shape (batch, 1)
        """
        batch_size = x.shape[0]
        nt, nx = self.input_shape
        
        # Reshape: (batch, nt*nx) -> (batch, nt, nx, 1)
        x = x.view(batch_size, nt, nx, 1)
        
        # Lift: (batch, nt, nx, 1) -> (batch, nt, nx, hidden)
        x = self.lift(x)
        
        # Permute to channel-first: (batch, hidden, nt, nx)
        x = x.permute(0, 3, 1, 2)
        
        # Fourier layers
        for spectral_conv, bypass_conv in zip(self.spectral_convs, self.bypass_convs):
            x1 = spectral_conv(x)
            x2 = bypass_conv(x)
            x = x1 + x2
            x = F.gelu(x)
        
        # Project to scalar
        x = self.proj(x)
        
        return x


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # Quick test
    batch_size = 8
    nt, nx = 20, 128
    input_dim = nt * nx
    
    model = FNO2d(
        modes_t=12,
        modes_x=12,
        hidden_channels=32,
        n_layers=4,
        input_shape=(nt, nx)
    )
    
    print(f"FNO Parameters: {count_parameters(model):,}")
    
    # Test forward pass
    x = torch.randn(batch_size, input_dim)
    y = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    
    # Test backward pass
    loss = y.sum()
    loss.backward()
    print("Backward pass successful")


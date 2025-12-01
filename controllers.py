import torch
import torch.nn as nn

class FIRHistoryController(nn.Module):
    """
    Controller:
        u_t = sum_{i=0}^H K_i y_{t-i}

    - K has shape (H+1, dim_u, dim_y)
    - y_t is observed with shape (B, dim_y, 1)
    - u_t is returned with shape (B, dim_u, 1)
    - Maintains internal history of past outputs y_{t-i}.
    """
    def __init__(self, dim_y: int, dim_u: int, H: int):
        super().__init__()
        self.dim_y = dim_y
        self.dim_u = dim_u
        self.H = H

        # K[i] is K_i in the formula
        self.K = nn.Parameter(
            0.01 * torch.randn(H + 1, dim_u, dim_y)
        )

        # History buffer: will be initialized on first forward
        self.register_buffer("y_hist", None)

    def reset_state(self, batch_size: int, device=None, dtype=None):
        """
        Reset internal history at the beginning of each rollout.
        """
        if device is None:
            device = self.K.device
        if dtype is None:
            dtype = self.K.dtype

        self.y_hist = torch.zeros(
            batch_size, self.H + 1, self.dim_y,
            device=device, dtype=dtype
        )

    def forward(self, y_t: torch.Tensor) -> torch.Tensor:
        """
        One step:
            input:  y_t  (B, dim_y, 1)
            output: u_t  (B, dim_u, 1)

        Keeps internal history updated.
        """
        # y_t: (B, dim_y, 1) -> (B, dim_y)
        assert y_t.dim() == 3
        B, dim_y, one = y_t.shape
        assert one == 1, "Last dim of y_t must be 1"
        assert dim_y == self.dim_y, "dim_y mismatch"
        y_flat = y_t[..., 0]  # (B, dim_y)

        # Initialize history if needed or if batch size changed
        if self.y_hist is None or self.y_hist.shape[0] != B:
            self.reset_state(batch_size=B, device=y_t.device, dtype=y_t.dtype)

        # Roll history: shift along time dimension
        # y_hist: (B, H+1, dim_y)
        # After roll, index 0 will hold y_t
        # Avoid in-place operations that can cause segfaults with no_grad()
        rolled_hist = torch.roll(self.y_hist, shifts=1, dims=1)
        # Create new tensor with updated first element
        self.y_hist = torch.cat([y_flat.unsqueeze(1), rolled_hist[:, 1:, :]], dim=1)

        # Compute u_t = sum_i K_i y_{t-i}
        # y_hist: (B, H+1, dim_y)
        # K:      (H+1, dim_u, dim_y)
        # => u:   (B, dim_u)
        u = torch.einsum("bhd,hud->bu", self.y_hist, self.K)

        # Return with shape (B, dim_u, 1) for consistency with your code
        return u.unsqueeze(-1)

class LDCController(nn.Module):
    """
    Linear Dynamical Controller (LDC):
    
        s_{t+1} = A_pi s_t + B_pi y_t
        u_t     = C_pi s_t
    
    Args:
        dim_y : dimension of output y_t (observation).
        dim_u : dimension of control u_t.
        dim_s : dimension of controller state s_t (hidden memory).
    """

    def __init__(self, dim_y: int, dim_u: int, dim_s: int):
        super().__init__()

        self.dim_y = dim_y
        self.dim_u = dim_u
        self.dim_s = dim_s

        # Trainable parameters
        self.A_pi = nn.Parameter(torch.randn(dim_s, dim_s) * 0.05)
        self.B_pi = nn.Parameter(torch.randn(dim_s, dim_y) * 0.05)
        self.C_pi = nn.Parameter(torch.randn(dim_u, dim_s) * 0.05)

        # State buffer (not a parameter)
        self.register_buffer("s", None)

    def reset_state(self, batch_size: int, device=None, dtype=None):
        """
        Initialize controller state for new rollout.
        s: (B, dim_s, 1)
        """
        if device is None:
            device = next(self.parameters()).device
        if dtype is None:
            dtype = next(self.parameters()).dtype

        self.s = torch.zeros(batch_size, self.dim_s, 1, device=device, dtype=dtype)

    def forward(self, y_t: torch.Tensor):
        """
        One-step update:
        y_t:  (batch, dim_y, 1)
        
        Returns:
            u_t: (batch, dim_u, 1)
        """

        # s_{t+1} = A_pi s_t + B_pi y_t
        # need batch matrix multiplication → torch.matmul does broadcasting
        # (batch, dim_s, 1) ← (dim_s, dim_s) @ (batch, dim_s, 1) + ...
        self.s = (self.A_pi @ self.s) + (self.B_pi @ y_t)

        # u_t = C_pi s_t
        u_t = self.C_pi @ self.s
        return u_t

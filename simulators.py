import torch

def lds_sim(A: torch.Tensor, B: torch.Tensor, x_batch: torch.Tensor, u_batch: torch.Tensor) -> torch.Tensor:
    """
    Linear Dynamical System Simulator.

    Args:
        A: State transition matrix
        B: Control matrix
        x_batch: State batch
        u_batch: Control batch
    Returns:
        Next state batch
    """

    return A @ x_batch + B @ u_batch

def lds_obs(C: torch.Tensor, x_batch: torch.Tensor) -> torch.Tensor:
    """
    Linear Dynamical System Observation.

    Args:
        C: Observation matrix
        x_batch: State batch
    Returns:
        Observation batch
    """
    return C @ x_batch
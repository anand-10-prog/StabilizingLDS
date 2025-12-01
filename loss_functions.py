import torch

def quadratic_loss(Q: torch.Tensor, R: torch.Tensor, x_batch: torch.Tensor, u_batch: torch.Tensor) -> torch.Tensor:
    """
    Quadratic loss function.

    Args:
        Q: State cost matrix
        R: Control cost matrix
        x_batch: State batch
        u_batch: Control batch
    Returns:
        Mean Loss
    """

    x = x_batch.squeeze(-1)  # (B, dim_x)
    u = u_batch.squeeze(-1)  # (B, dim_u)

    # l_b = x^T Q x + u^T R u
    x_cost = torch.einsum('bi,ij,bj->b', x, Q, x)
    u_cost = torch.einsum('bi,ij,bj->b', u, R, u)

    return (x_cost + u_cost).mean()
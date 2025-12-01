import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from typing import Callable
from functools import partial

from train import discount_annealing, avg_discounted_loss, sample_unit_sphere
from simulators import lds_sim, lds_obs
from loss_functions import quadratic_loss
from controllers import FIRHistoryController


def create_unstable_system(
    dim_x: int, 
    dim_u: int, 
    rho: float = 2.0, 
    seed: int = 42
):
    """
    Create an unstable linear system with spectral radius rho.
    
    Args:
        dim_x: State dimension
        dim_u: Control dimension
        rho: Target spectral radius (max eigenvalue magnitude)
        seed: Random seed for reproducibility
    
    Returns:
        A, B: System matrices (A: state transition, B: control)
    """
    torch.manual_seed(seed)
    
    # Create diagonal A with spectral radius = rho
    # First eigenvalue is rho, others are random in (-rho, rho)
    diag_elements = torch.zeros(dim_x)
    diag_elements[0] = rho  # Max eigenvalue
    
    # Remaining elements in (-rho, rho)
    epsilon = 1e-5
    range_width = 2 * (rho - epsilon)
    diag_elements[1:] = (torch.rand(dim_x - 1) * range_width) - (rho - epsilon)
    
    A = torch.diag(diag_elements)
    
    # Random control matrix
    B = torch.randn(dim_x, dim_u)
    
    return A, B


def create_observation_matrix(
    dim_x: int,
    dim_y: int,
    obs_type: str = "partial",
    seed: int = 42
):
    """
    Create observation matrix C for linear observation model y = Cx.
    
    Args:
        dim_x: State dimension
        dim_y: Observation dimension
        obs_type: Type of observation - "full" (C = I) or "partial" (random Gaussian)
        seed: Random seed for reproducibility
    
    Returns:
        C: Observation matrix of shape (dim_y, dim_x)
    """
    torch.manual_seed(seed)
    
    if obs_type == "full":
        assert dim_x == dim_y, f"For full observation, dim_x ({dim_x}) must equal dim_y ({dim_y})"
        C = torch.eye(dim_x)
    elif obs_type == "partial":
        # Partial observation: random Gaussian matrix
        C = torch.randn(dim_y, dim_x)
    else:
        raise ValueError(f"Unknown observation type: {obs_type}. Use 'full' or 'partial'.")
    
    return C


def validate_controller(
    sim: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs: Callable[[torch.Tensor], torch.Tensor],
    controller: nn.Module,
    dim_x: int,
    T: int = 200,
    num_trajectories: int = 5,
):
    """
    Run validation rollouts to check if the controller stabilizes the system.
    
    Returns:
        norms: List of state norms over time for each trajectory
    """
    controller.eval()
    device = next(controller.parameters()).device
    dtype = next(controller.parameters()).dtype
    
    all_norms = []
    
    with torch.no_grad():
        for traj in range(num_trajectories):
            # Sample initial state from unit sphere
            x = sample_unit_sphere(1, dim_x, device=device, dtype=dtype)
            
            # Reset controller state if needed
            if hasattr(controller, "reset_state"):
                controller.reset_state(1, device=device)
            
            norms = [x.norm().item()]
            
            for t in range(T):
                y = obs(x)
                u = controller(y)
                x = sim(x, u)
                norms.append(x.norm().item())
            
            all_norms.append(norms)
    
    return all_norms


def plot_validation(norms_list: list, save_path: str = "validation_stability.png"):
    """Plot validation trajectories showing state norms over time."""
    plt.figure(figsize=(10, 6))
    
    for i, norms in enumerate(norms_list):
        plt.plot(norms, alpha=0.7, label=f"Trajectory {i+1}")
    
    plt.xlabel("Time Step")
    plt.ylabel("State Norm ||x_t||")
    plt.title("Validation: State Norm Over Time")
    plt.yscale("log")
    plt.grid(True, which="both", ls="-", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved validation plot to {save_path}")


if __name__ == "__main__":
    # Use float64 for numerical stability with unstable systems
    torch.set_default_dtype(torch.float64)
    
    # System configuration
    dim_x = 10
    dim_u = 1
    rho = 2.0  # Spectral radius (unstable system)
    
    # Observation configuration
    obs_type = "partial"  # "full" or "partial"
    dim_y = 5  # Observation dimension (for partial observation, should be < dim_x)
    H = 3  # History length for FIRHistoryController
    
    print("=" * 60)
    print("Discount Annealing for Stabilizing Linear Dynamical Systems")
    print("=" * 60)
    print(f"System dimensions: dim_x={dim_x}, dim_u={dim_u}")
    print(f"Spectral radius: rho={rho}")
    print(f"Observation type: {obs_type}, dim_y={dim_y}")
    print(f"Controller: FIRHistoryController (H={H})")
    print()
    
    # Create unstable system (A, B)
    A, B = create_unstable_system(
        dim_x, dim_u, 
        rho=rho, 
        seed=42
    )
    
    # Create observation matrix C
    C = create_observation_matrix(
        dim_x, dim_y,
        obs_type=obs_type,
        seed=42
    )
    spectral_radius = torch.max(torch.abs(torch.linalg.eigvals(A))).item()
    print(f"System matrix A (spectral radius = {spectral_radius:.4f})")
    print(f"Observation matrix C: shape {C.shape}")
    if obs_type == "partial":
        print(f"  Partial observation: observing {dim_y} out of {dim_x} state dimensions")
    else:
        print(f"  Full observation: observing all {dim_x} state dimensions")
    print()
    
    # Create sim/obs/loss functions using functools.partial
    sim_fn = partial(lds_sim, A, B)
    obs_fn = partial(lds_obs, C)
    loss_fn = partial(quadratic_loss, torch.eye(dim_x), torch.eye(dim_u))
    
    # Create controller
    controller = FIRHistoryController(dim_y=dim_y, dim_u=dim_u, H=H)
    print(f"Created FIRHistoryController: dim_y={dim_y}, dim_u={dim_u}, H={H}")
    print()
    
    # Run discount annealing
    print("Starting discount annealing...")
    print()
    
    final_gamma = discount_annealing(
        sim=sim_fn,
        obs=obs_fn,
        controller=controller,
        loss_fn=loss_fn,
        gamma0=0.1,
        T=200,
        batch_size=128,
        dim_x=dim_x,
        dim_u=dim_u,
        max_steps_per_stage=2000,
        max_outer_iters=40,
        max_search_iters=20,
        lr=1e-3,
        c1=2.5,
        c2=8.0,
    )
    
    print()
    print("=" * 60)
    print(f"Discount annealing completed. Final gamma: {final_gamma:.6f}")
    print("=" * 60)
    print()
    
    # Validation: check if controller stabilizes the system
    print("Running validation rollouts...")
    norms_list = validate_controller(
        sim=sim_fn,
        obs=obs_fn,
        controller=controller,
        dim_x=dim_x,
        T=200,
        num_trajectories=5,
    )
    
    # Plot results
    plot_validation(norms_list, save_path="validation_stability.png")
    
    # Check if system is stabilized (norms should decrease or stay bounded)
    final_norms = [norms[-1] for norms in norms_list]
    max_final_norm = max(final_norms)
    print(f"\nFinal state norms: {[f'{n:.4e}' for n in final_norms]}")
    
    if max_final_norm < 1.0:
        print("✓ System appears to be stabilized (final norms < 1.0)")
    elif max_final_norm < 10.0:
        print("⚠ System may be partially stabilized (final norms < 10.0)")
    else:
        print("✗ System may not be fully stabilized (final norms >= 10.0)")
    
    print("\nDone!")
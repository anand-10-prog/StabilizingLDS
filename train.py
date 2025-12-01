from typing import Callable, Optional
import torch
from torch import nn

from loss_functions import quadratic_loss
from simulators import lds_sim, lds_obs
from controllers import FIRHistoryController, LDCController

def sample_unit_sphere(batch_size: int, dim_x: int, device=None, dtype=None) -> torch.Tensor:
    """
    Sample batch of vectors uniformly from unit sphere in R^{dim_x}.
    Returns: (batch_size, dim_x, 1)
    """
    if device is None:
        device = torch.device("cpu")
    if dtype is None:
        dtype = torch.get_default_dtype()

    x0 = torch.randn(batch_size, dim_x, 1, device=device, dtype=dtype)
    norms = torch.norm(x0, dim=1, keepdim=True)  # shape (B, 1, 1)
    return x0 / (norms + 1e-8)


def avg_discounted_loss(
    sim: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs: Callable[[torch.Tensor], torch.Tensor],
    controller: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gamma: float,
    T: int,
    batch_size: int,
    dim_x: int,
    device=None,
    dtype=None,
) -> torch.Tensor:
    """
    Compute Monte-Carlo estimate of discounted loss:

        sum_{t=0}^{T-1} gamma^t * loss_fn(x_t, u_t),
        averaged over x_0 sampled from the unit sphere.

    Args:
        sim: function x_next = sim(x_batch, u_batch)
        obs: function y_batch = obs(x_batch)
        controller: trainable model with reset_state(batch_size)
        loss_fn: batch loss function: (x_batch, u_batch) -> (batch,)
        gamma: discount factor
        T: rollout horizon
        batch_size: number of parallel trajectories
        dim_x: dimension of state
    """

    # ------------------------------------------
    # Setup
    # ------------------------------------------
    if device is None:
        device = next(controller.parameters()).device
    if dtype is None:
        dtype = next(controller.parameters()).dtype

    # Sample initial x_0 from unit sphere
    x_batch = sample_unit_sphere(batch_size, dim_x, device=device, dtype=dtype)

    # Reset controller state
    if hasattr(controller, "reset_state"):
        controller.reset_state(batch_size, device=device)
    
    # discounted sum
    total_cost = torch.zeros(1, device=device, dtype=dtype)
    discount = 1.0

    # ------------------------------------------
    # Rollout
    # ------------------------------------------
    for t in range(T):

        # Compute observations
        # y_batch: (B, dim_y, 1)
        y_batch = obs(x_batch)

        # Controller produces control
        # u_batch: (B, dim_u, 1)
        u_batch = controller(y_batch)

        # Mean cost of each trajectory in batch: shape ()
        cost = loss_fn(x_batch, u_batch)

        # Add discounted cost
        total_cost += discount * cost

        # Evolve state
        x_batch = sim(x_batch, u_batch)

        # Update discount factor
        discount *= gamma

    # Return total cost
    return total_cost

def train_controller_for_gamma(
    sim: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs: Callable[[torch.Tensor], torch.Tensor],
    controller: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    gamma: float,
    T: int,
    batch_size: int,
    dim_x: int,
    dim_u: int,
    max_steps_per_stage: int = 2000,
    lr: float = 1e-3,
    early_stop: bool = True,
    patience: int = 30,
    eps: float = 0.001,
) -> float:
    """
    Inner loop: run policy gradient (via autograd) to approximately minimize
    J(K | gamma) for the current gamma.

    Returns the final scalar loss value (float).
    """
    
    controller.train()
    
     # For early stopping
    best_loss = float("inf")
    plateau_counter = 0

    last_loss_val = None

    for step in range(max_steps_per_stage):

        loss = avg_discounted_loss(
            sim=sim,
            obs=obs,
            controller=controller,
            loss_fn=loss_fn,
            gamma=gamma,
            T=T,
            batch_size=batch_size,
            dim_x=dim_x,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        last_loss_val = float(loss.item())

        # ---- Early Stopping Logic ----
        if early_stop:
            if last_loss_val < (1-eps)*best_loss:
                # Improved → reset counter
                plateau_counter = 0
                best_loss = last_loss_val
            else:
                # Not enough improvement → count toward plateau
                plateau_counter += 1

            if plateau_counter >= patience:
                # print(f"[gamma={gamma}] Early stopping at step {step}")
                break

    return last_loss_val if last_loss_val is not None else float("nan")


def find_next_gamma(
    sim: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs: Callable[[torch.Tensor], torch.Tensor],
    controller: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gamma_t: float,
    T: int,
    batch_size: int,
    dim_x: int,
    dim_u: int,
    c1: float = 2.5,
    c2: float = 8.0,
    max_search_iters: int = 20,
) -> float:
    """
    Step 4 of discount annealing (Figure 1 in the paper):

        Find gamma' in [gamma_t, 1] such that
            c1 * J(K | gamma_t) <= J(K | gamma') <= c2 * J(K | gamma_t).

    Uses a simple noisy binary search heuristic.
    """

    # If we're already at (or very close to) 1, just return 1
    if gamma_t >= 1.0 - 1e-8:
        return 1.0

    controller.eval()
    with torch.no_grad():
        J_t = avg_discounted_loss(
            sim=sim,
            obs=obs,
            controller=controller,
            loss_fn=loss_fn,
            gamma=gamma_t,
            T=T,
            batch_size=batch_size,
            dim_x=dim_x,
        ).item()

    low = gamma_t
    high = 1.0
    gamma_candidate = high  # fallback

    for _ in range(max_search_iters):
        mid = 0.5 * (low + high)

        controller.eval()
        with torch.no_grad():
            J_mid = avg_discounted_loss(
                sim=sim,
                obs=obs,
                controller=controller,
                loss_fn=loss_fn,
                gamma=mid,
                T=T,
                batch_size=batch_size,
                dim_x=dim_x,
            ).item()

        ratio = J_mid / (J_t + 1e-8)

        if c1 <= ratio <= c2:
            gamma_candidate = mid
            break

        # If J_mid is too small, increase gamma (move low up)
        if ratio < c1:
            low = mid
            gamma_candidate = mid
        else:
            # J_mid too large → decrease gamma (move high down)
            high = mid

    return float(gamma_candidate)

def discount_annealing(
    sim: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    obs: Callable[[torch.Tensor], torch.Tensor],
    controller: nn.Module,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    gamma0: float,
    T: int,
    batch_size: int,
    dim_x: int,
    dim_u: int,
    max_steps_per_stage: int = 2000,
    max_outer_iters: int = 40,
    max_search_iters: int = 20,
    lr: float = 1e-3,
    c1: float = 2.5,
    c2: float = 8.0,
) -> float:
    """
    Full discount annealing loop (Algorithm in Figure 1):

        1. Start from discount gamma0 and a controller K (typically K=0).
        2. For t = 0, 1, 2, ...
           a) Run policy gradient to approximately minimize J(K_t | gamma_t).
           b) If gamma_t ~ 1, stop and return K_t.
           c) Find a larger gamma_{t+1} via find_next_gamma.
           d) Set K_{t+1} ← K_t (initialized at the old solution), repeat.

    Returns:
        final_gamma: the last discount factor used (ideally ~ 1.0).

    Side effect:
        The passed `controller` object is trained in-place.
    """

    gamma = float(gamma0)
    optimizer = torch.optim.Adam(controller.parameters(), lr=lr)

    for outer in range(max_outer_iters):
        # --- Step 2: Policy gradient at current gamma_t ---
        print("outer iter: ", outer)
        train_controller_for_gamma(
            sim=sim,
            obs=obs,
            controller=controller,
            loss_fn=loss_fn,
            optimizer=optimizer,
            gamma=gamma,
            T=T,
            batch_size=batch_size,
            dim_x=dim_x,
            dim_u=dim_u,
            max_steps_per_stage=max_steps_per_stage,
            lr=lr,
        )

        # If we've essentially reached gamma=1, one more refinement and exit
        if gamma >= 1.0 - 1e-6:
            break

        # --- Step 4: search for new gamma_{t+1} ---
        gamma_next = find_next_gamma(
            sim=sim,
            obs=obs,
            controller=controller,
            loss_fn=loss_fn,
            gamma_t=gamma,
            T=T,
            batch_size=batch_size,
            dim_x=dim_x,
            dim_u=dim_u,
            c1=c1,
            c2=c2,
            max_search_iters=max_search_iters,
        )
        gamma = gamma_next

    return gamma
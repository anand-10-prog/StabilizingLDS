# Stabilizing Linear Dynamical Systems via Discount Annealing

Implementation of the discount annealing algorithm from ["Stabilizing Dynamical Systems via Policy Gradient Methods"](Stabilization_paper_Max.pdf) by Perdomo, Umenberger, and Simchowitz (2021).

This repository provides a model-free approach to stabilizing unknown linear dynamical systems using policy gradient methods with discount annealing.

## Overview

The algorithm stabilizes unstable linear systems by:
1. Starting with a small discount factor γ₀
2. Training a controller to minimize the discounted LQR cost
3. Gradually increasing the discount factor using a binary search heuristic
4. Repeating until γ ≈ 1, yielding a stabilizing controller

## Features

- **Linear Dynamical Systems**: Support for unstable systems with configurable spectral radius
- **Partial Observations**: Works with both full-state and partial observations
- **FIR History Controller**: Finite Impulse Response controller that uses observation history
- **Discount Annealing**: Implements the discount annealing algorithm from the paper
- **Modular Design**: Clean separation of dynamics, controllers, simulators, and training

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd StabilizingLDS
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Example

Run the main script to stabilize a linear system:

```bash
python main.py
```

This will:
- Create an unstable linear system (spectral radius = 2.0)
- Train a FIR history controller using discount annealing
- Validate the learned controller
- Generate plots showing stability

### Configuration

Edit `main.py` to customize:

```python
# System configuration
dim_x = 10          # State dimension
dim_u = 1           # Control dimension
rho = 2.0           # Spectral radius (unstable system)

# Observation configuration
obs_type = "partial"  # "full" or "partial"
dim_y = 5            # Observation dimension
H = 3                # History length for FIRHistoryController
```

## Project Structure

```
StabilizingLDS/
├── main.py              # Main entry point
├── train.py             # Discount annealing training loop
├── controllers.py       # FIRHistoryController and LDCController
├── simulators.py        # Linear system simulator
├── loss_functions.py    # Quadratic loss function
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Key Components

### Controllers

- **FIRHistoryController**: Finite Impulse Response controller that uses observation history
  - `u_t = Σ_{i=0}^H K_i y_{t-i}`
  - Maintains internal history buffer

- **LDCController**: Linear Dynamical Controller with internal state

### Training

The `discount_annealing` function implements the main algorithm:
1. Train controller for current discount factor γ
2. Search for next discount factor γ' using binary search
3. Repeat until γ ≈ 1

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{perdomo2021stabilizing,
  title={Stabilizing Dynamical Systems via Policy Gradient Methods},
  author={Perdomo, Juan C. and Umenberger, Jack and Simchowitz, Max},
  journal={arXiv preprint arXiv:2110.12345},
  year={2021}
}
```

## License

[Add your license here]

## Contributing

[Add contribution guidelines if desired]


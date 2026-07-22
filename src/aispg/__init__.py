"""Policy gradient with approximate information states in POMDPs.

Reference implementation for "Policy Gradient with Approximate Information in
Partially Observable Markov Decision Processes" (see paper/new_main.tex).
"""

import os

# JAX preallocates 75% of device memory by default, which starves PyTorch when
# both share one GPU. mjollnir-backed environments run JAX in the same process
# as the torch agent, so this must be set before jax is first imported.
# setdefault, not assignment: a user who set this deliberately keeps their value.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

__version__ = "0.1.0"

__all__ = ["__version__"]

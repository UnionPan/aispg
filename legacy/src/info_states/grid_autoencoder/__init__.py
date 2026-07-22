"""Grid autoencoder dataset/training utilities (multi-agent, frozen).

The GridAutoencoder model itself moved to
src/info_states/grid_autoencoder/model.py, since it has no multi-agent
coupling. This package retains only the dataset and training utilities
that depend on the frozen lib.grid multi-agent environments. Its imports
are expected to be broken; do not fix them. See legacy/README.md.
"""

from .dataset import GridRolloutDataset, collect_rollouts

__all__ = [
    "GridRolloutDataset",
    "collect_rollouts",
]

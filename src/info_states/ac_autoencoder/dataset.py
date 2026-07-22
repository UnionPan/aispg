"""Dataset utilities for Almgren-Chriss autoencoder training."""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from lib.fin.simulations.multi_agent_ac_env import (
    make_multi_agent_ac_env,
    MultiAgentACParams,
)


class ACRolloutDataset(Dataset):
    """Dataset of A-C observation vectors stored as an array."""

    def __init__(self, observations: np.ndarray):
        self.observations = observations.astype(np.float32)

    def __len__(self) -> int:
        return self.observations.shape[0]

    def __getitem__(self, idx: int) -> torch.Tensor:
        return torch.from_numpy(self.observations[idx])


def collect_ac_rollouts(
    n_agents: int = 2,
    episodes: int = 500,
    n_steps: int = 20,
    seed: int = 0,
    X_0: float = 500_000,
    sigma: float = 0.02,
    gamma_impact: float = 2.5e-7,
    eta: float = 2.5e-6,
    observe_aggregate_volume: bool = False,
) -> Tuple[np.ndarray, int]:
    """Collect observations from multi-agent A-C env with random policies.

    Returns:
        observations: (N_total, obs_dim) array of all observations
        obs_dim: observation dimension
    """
    env = make_multi_agent_ac_env(
        n_agents=n_agents,
        X_0=X_0,
        sigma=sigma,
        gamma=gamma_impact,
        eta=eta,
        n_steps=n_steps,
        observe_aggregate_volume=observe_aggregate_volume,
    )

    observations = []

    for ep in range(episodes):
        obs_dict, _ = env.reset(seed=seed + ep)
        for obs in obs_dict.values():
            observations.append(obs)

        done = False
        while not done:
            # Random actions: each agent sells a random fraction
            actions = {
                agent: np.array([np.random.uniform(0, 0.3)])
                for agent in env.agents
            }
            obs_dict, _, terms, truncs, _ = env.step(actions)
            for agent in env.agents:
                if agent in obs_dict:
                    observations.append(obs_dict[agent])
            done = all(terms.get(a, True) or truncs.get(a, True) for a in env.possible_agents)

    data = np.stack(observations, axis=0)
    obs_dim = data.shape[1]
    return data, obs_dim


def save_rollouts(path: str, observations: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, observations)


def load_rollouts(path: str) -> np.ndarray:
    return np.load(path)

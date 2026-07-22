"""Train an MLP autoencoder on Almgren-Chriss rollout observations."""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.info_states.ac_autoencoder.dataset import (
    collect_ac_rollouts,
    load_rollouts,
    save_rollouts,
    ACRolloutDataset,
)
from src.info_states.ac_autoencoder.model import ACAutoencoder


def train(
    observations: np.ndarray,
    obs_dim: int,
    latent_dim: int,
    hidden_dim: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: str,
    model_dir: str,
    log_dir: str | None = None,
):
    dataset = ACRolloutDataset(observations)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ACAutoencoder(obs_dim, latent_dim=latent_dim, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = torch.nn.MSELoss()

    os.makedirs(model_dir, exist_ok=True)

    # Optional tensorboard
    writer = None
    if log_dir:
        try:
            from torch.utils.tensorboard import SummaryWriter
            writer = SummaryWriter(log_dir=log_dir)
        except ImportError:
            pass

    for epoch in range(1, epochs + 1):
        losses = []
        for batch in loader:
            batch = batch.to(device)
            recon = model(batch)
            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        avg_loss = float(np.mean(losses)) if losses else 0.0
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch}/{epochs}  loss={avg_loss:.6f}")
        if writer:
            writer.add_scalar("train/epoch_loss", avg_loss, epoch)
        if epoch % 50 == 0:
            torch.save(model.state_dict(), os.path.join(model_dir, f"ac_autoencoder_ep{epoch}.pth"))

    final_path = os.path.join(model_dir, "ac_autoencoder_final.pth")
    torch.save(model.state_dict(), final_path)
    if writer:
        writer.close()
    print(f"Saved final model to {final_path}")
    return model


def main():
    parser = argparse.ArgumentParser(description="Almgren-Chriss autoencoder training")
    # Env params
    parser.add_argument("--n_agents", type=int, default=2)
    parser.add_argument("--n_steps", type=int, default=20)
    parser.add_argument("--X_0", type=float, default=500_000)
    parser.add_argument("--sigma", type=float, default=0.02)
    parser.add_argument("--gamma_impact", type=float, default=2.5e-7)
    parser.add_argument("--eta", type=float, default=2.5e-6)
    parser.add_argument("--observe_aggregate_volume", action="store_true")
    # Data
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--dataset_path", default=None, help="Load pre-collected rollouts")
    parser.add_argument("--collect_only", action="store_true")
    # Model
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--hidden_dim", type=int, default=64)
    # Training
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    # Output
    parser.add_argument("--output_dir", default="ac_autoencoder_runs")
    parser.add_argument("--log_dir", default=None)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    run_id = f"ac_{args.n_agents}ag_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir = os.path.join(args.output_dir, run_id)
    data_dir = os.path.join(run_dir, "data")
    model_dir = os.path.join(run_dir, "models")
    log_dir = args.log_dir or os.path.join(run_dir, "tb")

    # Collect or load data
    if args.dataset_path:
        observations = load_rollouts(args.dataset_path)
        obs_dim = observations.shape[1]
        print(f"Loaded {observations.shape[0]} observations (dim={obs_dim})")
    else:
        print(f"Collecting rollouts: {args.episodes} episodes, {args.n_agents} agents, "
              f"{args.n_steps} steps...")
        observations, obs_dim = collect_ac_rollouts(
            n_agents=args.n_agents,
            episodes=args.episodes,
            n_steps=args.n_steps,
            seed=args.seed,
            X_0=args.X_0,
            sigma=args.sigma,
            gamma_impact=args.gamma_impact,
            eta=args.eta,
            observe_aggregate_volume=args.observe_aggregate_volume,
        )
        os.makedirs(data_dir, exist_ok=True)
        dataset_path = os.path.join(data_dir, "rollouts.npy")
        save_rollouts(dataset_path, observations)
        print(f"Collected {observations.shape[0]} observations (dim={obs_dim}), "
              f"saved to {dataset_path}")

    if args.collect_only:
        return

    print(f"\nTraining ACAutoencoder: obs_dim={obs_dim}, latent_dim={args.latent_dim}, "
          f"hidden_dim={args.hidden_dim}")
    train(
        observations=observations,
        obs_dim=obs_dim,
        latent_dim=args.latent_dim,
        hidden_dim=args.hidden_dim,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        device=args.device,
        model_dir=model_dir,
        log_dir=log_dir,
    )


if __name__ == "__main__":
    main()

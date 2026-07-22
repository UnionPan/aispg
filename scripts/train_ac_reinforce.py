#!/usr/bin/env python
"""
Train REINFORCE agents on Multi-Agent Almgren-Chriss Optimal Execution.

Uses a pretrained AC autoencoder as the observation compressor,
feeding into an LSTM info state encoder + REINFORCE policy.

Usage:
    python scripts/train_ac_reinforce.py --ae_path ac_autoencoder_runs/.../models/ac_autoencoder_final.pth
    python scripts/train_ac_reinforce.py --n_agents 2 --n_episodes 3000

Author: Yunian Pan
Email: yp1170@nyu.edu
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.training.ac_reinforce_trainer import ACREINFORCETrainer, ACREINFORCEConfig


def main(args):
    device = args.device
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = 'cpu'

    config = ACREINFORCEConfig(
        n_agents=args.n_agents,
        n_steps=args.n_steps,
        X_0=args.X_0,
        gamma_impact=args.gamma_impact,
        eta=args.eta,
        sigma=args.sigma,
        n_action_bins=args.n_action_bins,
        ae_pretrained_path=args.ae_path,
        ae_latent_dim=args.ae_latent_dim,
        ae_hidden_dim=args.ae_hidden_dim,
        freeze_autoencoder=not args.finetune_ae,
        info_state_dim=args.info_state_dim,
        lstm_num_layers=args.lstm_num_layers,
        lr=args.lr,
        gamma=args.gamma,
        entropy_coef=args.entropy_coef,
        max_grad_norm=args.max_grad_norm,
        hidden_dim=args.hidden_dim,
        share_policy=args.share_policy,
        n_episodes=args.n_episodes,
        update_freq=args.update_freq,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        save_path=args.save_path,
        device=device,
        seed=args.seed,
    )

    print("=" * 60)
    print("Multi-Agent A-C REINFORCE Training")
    print("=" * 60)
    print(f"Agents: {config.n_agents}")
    print(f"Steps: {config.n_steps}")
    print(f"Episodes: {config.n_episodes}")
    print(f"Info State: {'AE+LSTM' if config.ae_pretrained_path else 'LSTM'} "
          f"(dim={config.info_state_dim})")
    if config.ae_pretrained_path:
        print(f"AE path: {config.ae_pretrained_path}")
        print(f"AE frozen: {config.freeze_autoencoder}")
    print(f"Actions: {config.n_action_bins} discrete bins")
    print(f"Device: {device}")
    print("=" * 60)

    trainer = ACREINFORCETrainer(config)

    if args.load_checkpoint:
        trainer.load_checkpoint(args.load_checkpoint)

    trainer.train(progress_bar=not args.no_progress)
    trainer.save_checkpoint(config.n_episodes)

    return trainer


def parse_args():
    parser = argparse.ArgumentParser(
        description='Train REINFORCE on Multi-Agent A-C Execution',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    env = parser.add_argument_group('Environment')
    env.add_argument('--n_agents', type=int, default=2)
    env.add_argument('--n_steps', type=int, default=20)
    env.add_argument('--X_0', type=float, default=100_000)
    env.add_argument('--gamma_impact', type=float, default=2.5e-7)
    env.add_argument('--eta', type=float, default=2.5e-6)
    env.add_argument('--sigma', type=float, default=0.02)
    env.add_argument('--n_action_bins', type=int, default=21)

    ae = parser.add_argument_group('Autoencoder')
    ae.add_argument('--ae_path', type=str, default=None,
                    help='Path to pretrained AC autoencoder weights')
    ae.add_argument('--ae_latent_dim', type=int, default=16)
    ae.add_argument('--ae_hidden_dim', type=int, default=64)
    ae.add_argument('--finetune_ae', action='store_true',
                    help='Unfreeze autoencoder during RL training')

    info = parser.add_argument_group('Info State')
    info.add_argument('--info_state_dim', type=int, default=32)
    info.add_argument('--lstm_num_layers', type=int, default=1)

    rl = parser.add_argument_group('REINFORCE')
    rl.add_argument('--lr', type=float, default=3e-4)
    rl.add_argument('--gamma', type=float, default=0.99)
    rl.add_argument('--entropy_coef', type=float, default=0.01)
    rl.add_argument('--max_grad_norm', type=float, default=0.5)
    rl.add_argument('--hidden_dim', type=int, default=128)
    rl.add_argument('--share_policy', action='store_true', default=True)
    rl.add_argument('--no_share_policy', action='store_false', dest='share_policy')

    train = parser.add_argument_group('Training')
    train.add_argument('--n_episodes', type=int, default=3000)
    train.add_argument('--update_freq', type=int, default=10)
    train.add_argument('--eval_freq', type=int, default=100)
    train.add_argument('--save_freq', type=int, default=500)
    train.add_argument('--save_path', type=str, default='./checkpoints/ac_reinforce')

    sys_g = parser.add_argument_group('System')
    sys_g.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda', 'mps'])
    sys_g.add_argument('--seed', type=int, default=42)
    sys_g.add_argument('--no_progress', action='store_true')
    sys_g.add_argument('--load_checkpoint', type=str, default=None)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    main(args)

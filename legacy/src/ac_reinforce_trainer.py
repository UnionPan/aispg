"""
REINFORCE Trainer for Multi-Agent Almgren-Chriss Optimal Execution.

Two independent REINFORCE agents, each using a pretrained AC autoencoder
+ LSTM as their information state encoder. The autoencoder is frozen;
only the LSTM and policy network are trained.

Author: Yunian Pan
Email: yp1170@nyu.edu
"""

from typing import Dict, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from tqdm import tqdm
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lib.fin.simulations import (
    make_multi_agent_ac_env,
    DiscretizeActionWrapper,
)
from lib.fin.agents import (
    create_nash_multi_agent_policy,
    MultiAgentPolicy,
)

from src.info_states import ACAutoEncoderLSTMInfoState, LSTMInfoState
from src.pg_agents import PolicyNetwork


@dataclass
class ACREINFORCEConfig:
    """Configuration for A-C REINFORCE training."""
    # Environment
    n_agents: int = 2
    n_steps: int = 20
    X_0: float = 100_000
    gamma_impact: float = 2.5e-7
    eta: float = 2.5e-6
    sigma: float = 0.02

    # Action discretization
    n_action_bins: int = 21

    # Info state — autoencoder
    ae_pretrained_path: Optional[str] = None
    ae_latent_dim: int = 16
    ae_hidden_dim: int = 64
    freeze_autoencoder: bool = True
    info_state_dim: int = 32
    lstm_num_layers: int = 1

    # REINFORCE
    lr: float = 3e-4
    gamma: float = 0.99
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    # Policy network
    hidden_dim: int = 128
    share_policy: bool = True

    # Training
    n_episodes: int = 3000
    update_freq: int = 10
    eval_freq: int = 100
    save_freq: int = 500
    save_path: str = './checkpoints/ac_reinforce'
    device: str = 'cpu'
    seed: int = 42


class ACREINFORCETrainer:
    """
    REINFORCE trainer for multi-agent Almgren-Chriss execution.

    Each agent: pretrained ACAutoencoder (frozen) -> LSTM -> PolicyNetwork.
    No critic / baseline — pure REINFORCE with discounted returns.
    """

    def __init__(self, config: ACREINFORCEConfig):
        self.config = config
        self.device = config.device

        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        # Create environment
        self.base_env = make_multi_agent_ac_env(
            n_agents=config.n_agents,
            n_steps=config.n_steps,
            X_0=config.X_0,
            gamma=config.gamma_impact,
            eta=config.eta,
            sigma=config.sigma,
        )
        self.env = DiscretizeActionWrapper(self.base_env, n_bins=config.n_action_bins)

        self.agent_ids = list(self.env.possible_agents)
        self.n_agents = len(self.agent_ids)
        sample_agent = self.agent_ids[0]
        self.obs_dim = int(np.prod(self.env.observation_space(sample_agent).shape))
        self.n_actions = self.env.action_space(sample_agent).n

        print(f"Environment: {self.n_agents} agents, obs_dim={self.obs_dim}, "
              f"n_actions={self.n_actions}")

        # Create networks
        self._create_networks()

        # Optimizer over trainable params only
        all_params = []
        seen_ids = set()
        for net in [*self.info_encoders.values(), *self.policies.values()]:
            if id(net) not in seen_ids:
                all_params.extend([p for p in net.parameters() if p.requires_grad])
                seen_ids.add(id(net))
        self.optimizer = torch.optim.Adam(all_params, lr=config.lr)

        # State
        self.episode_rewards = []
        self.training_metrics = []
        self.hidden_states = {}
        self.prev_actions = {}
        self.prev_rewards = {}
        self.episode_buffer = []

    def _create_networks(self):
        config = self.config

        def make_encoder():
            if config.ae_pretrained_path:
                return ACAutoEncoderLSTMInfoState(
                    obs_dim=self.obs_dim,
                    action_dim=self.n_actions,
                    latent_dim=config.ae_latent_dim,
                    ae_hidden_dim=config.ae_hidden_dim,
                    state_dim=config.info_state_dim,
                    num_layers=config.lstm_num_layers,
                    pretrained_path=config.ae_pretrained_path,
                    freeze_autoencoder=config.freeze_autoencoder,
                ).to(self.device)
            else:
                # Fallback: plain LSTM
                return LSTMInfoState(
                    obs_dim=self.obs_dim,
                    action_dim=self.n_actions,
                    state_dim=config.info_state_dim,
                    embed_dim=config.info_state_dim * 2,
                    num_layers=config.lstm_num_layers,
                ).to(self.device)

        def make_policy():
            return PolicyNetwork(
                state_dim=config.info_state_dim,
                action_dim=self.n_actions,
                hidden_dims=[config.hidden_dim, config.hidden_dim],
            ).to(self.device)

        if config.share_policy:
            shared_encoder = make_encoder()
            shared_policy = make_policy()
            self.info_encoders = {a: shared_encoder for a in self.agent_ids}
            self.policies = {a: shared_policy for a in self.agent_ids}
        else:
            self.info_encoders = {a: make_encoder() for a in self.agent_ids}
            self.policies = {a: make_policy() for a in self.agent_ids}

    def reset_episode_state(self):
        for agent_id in self.agent_ids:
            self.hidden_states[agent_id] = self.info_encoders[agent_id].init_hidden(
                1, self.device
            )
            self.prev_actions[agent_id] = torch.zeros(1, self.n_actions, device=self.device)
            self.prev_rewards[agent_id] = torch.zeros(1, 1, device=self.device)

    def select_actions(
        self,
        observations: Dict[str, np.ndarray],
        deterministic: bool = False,
    ) -> Dict[str, Dict[str, Any]]:
        results = {}
        with torch.no_grad():
            for agent_id in self.agent_ids:
                obs_tensor = torch.as_tensor(
                    observations[agent_id], dtype=torch.float32, device=self.device
                ).unsqueeze(0)

                info_state, self.hidden_states[agent_id] = self.info_encoders[agent_id](
                    obs_tensor,
                    action=self.prev_actions[agent_id],
                    reward=self.prev_rewards[agent_id],
                    hidden=self.hidden_states[agent_id],
                )
                action, log_prob = self.policies[agent_id].get_action(
                    info_state, deterministic=deterministic
                )
                results[agent_id] = {
                    'action': action.item(),
                    'log_prob': log_prob.item(),
                    'info_state': info_state.cpu().numpy(),
                }
        return results

    def collect_episode(self, seed: Optional[int] = None) -> Dict[str, float]:
        obs, _ = self.env.reset(seed=seed)
        self.reset_episode_state()

        episode_data = {
            agent_id: {
                'obs': [], 'actions': [], 'log_probs': [],
                'rewards': [], 'dones': [], 'info_states': [],
            }
            for agent_id in self.agent_ids
        }

        episode_rewards = {a: 0.0 for a in self.agent_ids}
        done = False
        step = 0

        while not done and step < self.config.n_steps:
            action_results = self.select_actions(obs)
            actions = {a: r['action'] for a, r in action_results.items()}

            next_obs, rewards, terms, truncs, _ = self.env.step(actions)

            for agent_id in self.agent_ids:
                episode_data[agent_id]['obs'].append(obs[agent_id])
                episode_data[agent_id]['actions'].append(actions[agent_id])
                episode_data[agent_id]['log_probs'].append(action_results[agent_id]['log_prob'])
                episode_data[agent_id]['info_states'].append(action_results[agent_id]['info_state'])
                episode_data[agent_id]['rewards'].append(rewards.get(agent_id, 0.0))
                episode_data[agent_id]['dones'].append(
                    float(terms.get(agent_id, False) or truncs.get(agent_id, False))
                )
                episode_rewards[agent_id] += rewards.get(agent_id, 0.0)

                # Update prev action/reward for info state
                one_hot = torch.zeros(1, self.n_actions, device=self.device)
                one_hot[0, actions[agent_id]] = 1.0
                self.prev_actions[agent_id] = one_hot
                self.prev_rewards[agent_id] = torch.tensor(
                    [[rewards.get(agent_id, 0.0)]], dtype=torch.float32, device=self.device
                )

            obs = next_obs
            done = all(terms.get(a, False) or truncs.get(a, False) for a in self.env.agents)
            step += 1

        self.episode_buffer.append(episode_data)
        return {
            **{f'{a}_return': episode_rewards[a] for a in self.agent_ids},
            'episode_length': step,
        }

    def update(self) -> Dict[str, float]:
        """Update using REINFORCE: -E[log pi(a|s) * G_t]."""
        if not self.episode_buffer:
            return {}

        total_policy_loss = 0.0
        total_entropy = 0.0
        n_steps_total = 0

        for episode_data in self.episode_buffer:
            for agent_id in self.agent_ids:
                ep = episode_data[agent_id]
                rewards = np.array(ep['rewards'])
                info_states = np.array(ep['info_states']).squeeze(1)
                actions = np.array(ep['actions'])
                T = len(rewards)
                if T == 0:
                    continue

                # Compute discounted returns
                returns = np.zeros(T)
                running = 0.0
                for t in reversed(range(T)):
                    running = rewards[t] + self.config.gamma * running
                    returns[t] = running

                # Normalize returns
                returns = (returns - returns.mean()) / (returns.std() + 1e-8)

                # To tensors
                info_t = torch.as_tensor(info_states, dtype=torch.float32, device=self.device)
                act_t = torch.as_tensor(actions, dtype=torch.long, device=self.device)
                ret_t = torch.as_tensor(returns, dtype=torch.float32, device=self.device)

                # Evaluate actions under current policy
                log_probs, entropy = self.policies[agent_id].evaluate_actions(info_t, act_t)

                policy_loss = -(log_probs * ret_t).mean()
                entropy_loss = -entropy.mean()

                total_policy_loss += policy_loss
                total_entropy += entropy.mean().item()
                n_steps_total += T

        # Average and backprop
        loss = total_policy_loss / max(len(self.episode_buffer) * self.n_agents, 1)
        loss += self.config.entropy_coef * (-total_entropy / max(n_steps_total, 1))

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for g in self.optimizer.param_groups for p in g['params']],
            self.config.max_grad_norm
        )
        self.optimizer.step()

        n_episodes = len(self.episode_buffer)
        self.episode_buffer = []

        return {
            'policy_loss': total_policy_loss.item() / max(n_episodes * self.n_agents, 1),
            'entropy': total_entropy / max(n_steps_total, 1),
        }

    def evaluate(self, n_episodes: int = 10) -> Dict[str, float]:
        eval_rewards = {a: [] for a in self.agent_ids}

        for ep in range(n_episodes):
            obs, _ = self.env.reset(seed=10000 + ep)
            self.reset_episode_state()
            ep_rewards = {a: 0.0 for a in self.agent_ids}
            done = False
            step = 0

            while not done and step < self.config.n_steps:
                action_results = self.select_actions(obs, deterministic=True)
                actions = {a: r['action'] for a, r in action_results.items()}
                obs, rewards, terms, truncs, _ = self.env.step(actions)

                for agent_id in self.agent_ids:
                    ep_rewards[agent_id] += rewards.get(agent_id, 0.0)
                    one_hot = torch.zeros(1, self.n_actions, device=self.device)
                    one_hot[0, actions[agent_id]] = 1.0
                    self.prev_actions[agent_id] = one_hot
                    self.prev_rewards[agent_id] = torch.tensor(
                        [[rewards.get(agent_id, 0.0)]], dtype=torch.float32, device=self.device
                    )

                done = all(terms.get(a, False) or truncs.get(a, False) for a in self.env.agents)
                step += 1

            for a in self.agent_ids:
                eval_rewards[a].append(ep_rewards[a])

        stats = {}
        for a in self.agent_ids:
            stats[f'{a}_mean'] = np.mean(eval_rewards[a])
            stats[f'{a}_std'] = np.std(eval_rewards[a])
        return stats

    def evaluate_vs_baselines(self, n_episodes: int = 50) -> Dict[str, float]:
        results = {}

        learned_stats = self.evaluate(n_episodes)
        results['learned_mean'] = np.mean([learned_stats[f'{a}_mean'] for a in self.agent_ids])

        # Nash
        nash_policies = create_nash_multi_agent_policy(self.base_env)
        nash_policy = MultiAgentPolicy(nash_policies)
        nash_rewards = []
        for ep in range(n_episodes):
            obs, infos = self.base_env.reset(seed=20000 + ep)
            total_r = 0.0
            done = False
            while not done:
                actions = nash_policy.act(obs, infos)
                obs, rewards, terms, truncs, infos = self.base_env.step(actions)
                total_r += sum(rewards.values())
                done = all(truncs.values())
            nash_rewards.append(total_r / self.n_agents)
            nash_policy.reset()
        results['nash_mean'] = np.mean(nash_rewards)
        results['nash_std'] = np.std(nash_rewards)

        # TWAP
        twap_policy = MultiAgentPolicy.all_twap(self.base_env.possible_agents)
        twap_rewards = []
        for ep in range(n_episodes):
            obs, infos = self.base_env.reset(seed=30000 + ep)
            total_r = 0.0
            done = False
            while not done:
                actions = twap_policy.act(obs, infos)
                obs, rewards, terms, truncs, infos = self.base_env.step(actions)
                total_r += sum(rewards.values())
                done = all(truncs.values())
            twap_rewards.append(total_r / self.n_agents)
            twap_policy.reset()
        results['twap_mean'] = np.mean(twap_rewards)
        results['twap_std'] = np.std(twap_rewards)

        results['vs_nash'] = results['learned_mean'] - results['nash_mean']
        results['vs_twap'] = results['learned_mean'] - results['twap_mean']
        return results

    def train(self, progress_bar: bool = True):
        print(f"Starting REINFORCE training for {self.config.n_episodes} episodes...")
        print(f"Agents: {self.agent_ids}")
        print(f"Info state: {'AE+LSTM' if self.config.ae_pretrained_path else 'LSTM'} "
              f"(dim={self.config.info_state_dim})")
        print(f"Device: {self.device}")

        episode_iter = range(self.config.n_episodes)
        if progress_bar:
            episode_iter = tqdm(episode_iter, desc="Training")

        for episode in episode_iter:
            episode_stats = self.collect_episode(seed=episode)
            self.episode_rewards.append(episode_stats)

            if (episode + 1) % self.config.update_freq == 0:
                metrics = self.update()
                self.training_metrics.append(metrics)

                if progress_bar:
                    recent = [s[f'{self.agent_ids[0]}_return']
                              for s in self.episode_rewards[-10:]]
                    episode_iter.set_postfix({
                        'avg_return': f'{np.mean(recent):.4f}',
                        'p_loss': f'{metrics.get("policy_loss", 0):.4f}',
                    })

            if (episode + 1) % self.config.eval_freq == 0:
                eval_stats = self.evaluate(n_episodes=10)
                if progress_bar:
                    tqdm.write(f"Episode {episode + 1}: {eval_stats}")

            if (episode + 1) % self.config.save_freq == 0:
                self.save_checkpoint(episode + 1)

        print("\nFinal evaluation vs baselines...")
        baseline_stats = self.evaluate_vs_baselines(n_episodes=50)
        print(f"Learned: {baseline_stats['learned_mean']:.4f}")
        print(f"Nash:    {baseline_stats['nash_mean']:.4f} +/- {baseline_stats['nash_std']:.4f}")
        print(f"TWAP:    {baseline_stats['twap_mean']:.4f} +/- {baseline_stats['twap_std']:.4f}")
        print(f"vs Nash: {baseline_stats['vs_nash']:+.4f}")
        print(f"vs TWAP: {baseline_stats['vs_twap']:+.4f}")

        return self.episode_rewards, self.training_metrics

    def save_checkpoint(self, episode: int):
        os.makedirs(self.config.save_path, exist_ok=True)
        checkpoint = {
            'episode': episode,
            'config': self.config,
            'info_encoders': {},
            'policies': {},
            'optimizer': self.optimizer.state_dict(),
        }
        saved = set()
        for i, (a, enc) in enumerate(self.info_encoders.items()):
            if id(enc) not in saved:
                checkpoint['info_encoders'][i] = enc.state_dict()
                saved.add(id(enc))
        saved = set()
        for i, (a, pol) in enumerate(self.policies.items()):
            if id(pol) not in saved:
                checkpoint['policies'][i] = pol.state_dict()
                saved.add(id(pol))

        path = f"{self.config.save_path}/checkpoint_ep{episode}.pt"
        torch.save(checkpoint, path)
        print(f"\nCheckpoint saved: {path}")

    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        loaded = {}
        for i, sd in checkpoint['info_encoders'].items():
            enc = list(self.info_encoders.values())[i]
            if id(enc) not in loaded:
                enc.load_state_dict(sd)
                loaded[id(enc)] = True
        loaded = {}
        for i, sd in checkpoint['policies'].items():
            pol = list(self.policies.values())[i]
            if id(pol) not in loaded:
                pol.load_state_dict(sd)
                loaded[id(pol)] = True
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        print(f"Loaded checkpoint: {path}")

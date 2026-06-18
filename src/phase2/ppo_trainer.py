"""
PPO Trainer — Phase 2 : Apprentissage par Renforcement.
Implémente Proximal Policy Optimization avec support multi-env et GAIL optionnel.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, List
from pathlib import Path
import logging
import time

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False

from config import (
    PPO_LR, PPO_GAMMA, PPO_GAE_LAMBDA, PPO_CLIP_EPS,
    PPO_ENTROPY_COEF, PPO_VALUE_COEF, PPO_MAX_GRAD_NORM,
    PPO_N_STEPS, PPO_N_EPOCHS, PPO_BATCH_SIZE, PPO_N_ENVS,
    PPO_TOTAL_TIMESTEPS, CHECKPOINTS_DIR, LOGS_DIR, OPP_EMBED_DIM
)
from src.models.network import MeleeAgent
from src.models.discriminator import GAILTrainer
from src.phase2.rollout_buffer import RolloutBuffer
from src.env.melee_env import MeleeEnv

logger = logging.getLogger(__name__)


class PPOTrainer:
    """
    PPO avec :
    - GAE (Generalized Advantage Estimation)
    - Entropy bonus (évite convergence prématurée)
    - Clipping PPO (stabilité)
    - Support GAIL (récompenses d'imitation optionnelles)
    - Multi-environment (n_envs instances Dolphin parallèles)
    """

    def __init__(self, agent: MeleeAgent,
                 envs: List[MeleeEnv],
                 gail_trainer: Optional[GAILTrainer] = None,
                 device: str = "auto"):

        self.agent = agent
        self.envs = envs
        self.n_envs = len(envs)
        self.gail = gail_trainer
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
            if device == "auto" else device
        )
        self.agent.to(self.device)

        self.optimizer = torch.optim.Adam(agent.parameters(), lr=PPO_LR, eps=1e-5)
        self.buffer = RolloutBuffer(PPO_N_STEPS, self.n_envs)

        # LSTM hidden states par environnement
        self.hidden_states = [None] * self.n_envs
        self.obs_buffers = [None] * self.n_envs
        self.opp_profiles = [np.zeros(OPP_EMBED_DIM, dtype=np.float32)] * self.n_envs

        # Logging
        self.writer = None
        if TB_AVAILABLE:
            log_dir = str(LOGS_DIR / "tensorboard" / "ppo")
            self.writer = SummaryWriter(log_dir)

        self.global_step = 0
        self.episode_count = 0
        self.episode_rewards: List[float] = []
        self.episode_lengths: List[int] = []

    def train(self, total_timesteps: int = PPO_TOTAL_TIMESTEPS,
              save_every: int = 100_000) -> MeleeAgent:
        """Lance l'entraînement PPO complet."""
        logger.info(f"[PPO] Début entraînement | {total_timesteps:,} timesteps | "
                    f"{self.n_envs} envs | device: {self.device}")

        # Reset initial de tous les envs
        self._reset_all_envs()

        n_updates = total_timesteps // (PPO_N_STEPS * self.n_envs)

        for update in range(1, n_updates + 1):
            t0 = time.time()

            # Collecter un rollout
            self._collect_rollout()

            # Calculer les retours et avantages (GAE)
            last_values = self._get_last_values()
            last_dones = np.zeros(self.n_envs, dtype=np.float32)
            self.buffer.compute_returns_and_advantages(last_values, last_dones)

            # Mise à jour PPO
            metrics = self._ppo_update()

            # Stats
            fps = (PPO_N_STEPS * self.n_envs) / (time.time() - t0)
            self.global_step += PPO_N_STEPS * self.n_envs

            if update % 10 == 0:
                mean_rew = np.mean(self.episode_rewards[-100:]) if self.episode_rewards else 0.0
                mean_len = np.mean(self.episode_lengths[-100:]) if self.episode_lengths else 0.0
                logger.info(
                    f"[PPO] Update {update:5d}/{n_updates} | "
                    f"Step {self.global_step:,} | "
                    f"FPS: {fps:.0f} | "
                    f"Rew: {mean_rew:.2f} | "
                    f"Len: {mean_len:.0f} | "
                    f"Loss_p: {metrics['policy_loss']:.4f} | "
                    f"Loss_v: {metrics['value_loss']:.4f}"
                )
                self._log_metrics(metrics, mean_rew, mean_len, fps)

            # Sauvegarde checkpoint
            if self.global_step % save_every == 0:
                path = str(CHECKPOINTS_DIR / f"ppo_step{self.global_step}.pt")
                self.agent.save(path)

            self.buffer.reset()

        # Sauvegarde finale
        final_path = str(CHECKPOINTS_DIR / "ppo_final.pt")
        self.agent.save(final_path)
        if self.writer:
            self.writer.close()

        return self.agent

    def _collect_rollout(self):
        """Collecte PPO_N_STEPS transitions depuis tous les environnements."""
        self.agent.eval()

        for step in range(PPO_N_STEPS):
            obs_batch = np.stack([b for b in self.obs_buffers], axis=0)  # (E, T, D)
            prof_batch = np.stack(self.opp_profiles, axis=0)             # (E, P)

            with torch.no_grad():
                obs_t = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
                prof_t = torch.tensor(prof_batch, dtype=torch.float32, device=self.device)

                # Collecter tous les hidden states
                actions_list, lp_list, val_list = [], [], []
                new_hiddens = []

                # Traiter par env (hidden states indépendants)
                for e in range(self.n_envs):
                    obs_e = obs_t[e:e+1]
                    prof_e = prof_t[e:e+1]
                    action, lp, val, new_h = self.agent.get_action(
                        obs_e, prof_e, self.hidden_states[e]
                    )
                    actions_list.append(action.item())
                    lp_list.append(lp.item())
                    val_list.append(val.squeeze().item())
                    new_hiddens.append(new_h)

                self.hidden_states = new_hiddens

            actions = np.array(actions_list)
            log_probs = np.array(lp_list)
            values = np.array(val_list)

            # Step dans chaque env
            rewards = np.zeros(self.n_envs)
            dones = np.zeros(self.n_envs)

            for e, (env, action) in enumerate(zip(self.envs, actions)):
                obs, rew, term, trunc, info = env.step(action)
                done = term or trunc
                rewards[e] = rew
                dones[e] = float(done)
                self.obs_buffers[e] = obs

                if done:
                    obs, _ = env.reset()
                    self.obs_buffers[e] = obs
                    self.hidden_states[e] = None
                    ep_rew = info.get("episode_reward", rew)
                    ep_len = info.get("episode_length", 1)
                    self.episode_rewards.append(float(ep_rew))
                    self.episode_lengths.append(int(ep_len))
                    self.episode_count += 1

            self.buffer.add(
                obs_batch, actions, rewards, dones, values, log_probs, prof_batch
            )

    def _get_last_values(self) -> np.ndarray:
        """Estime V(s_T) pour bootstrap GAE."""
        self.agent.eval()
        obs_batch = np.stack(self.obs_buffers, axis=0)
        prof_batch = np.stack(self.opp_profiles, axis=0)

        values = np.zeros(self.n_envs)
        with torch.no_grad():
            for e in range(self.n_envs):
                obs_e = torch.tensor(obs_batch[e:e+1], dtype=torch.float32, device=self.device)
                prof_e = torch.tensor(prof_batch[e:e+1], dtype=torch.float32, device=self.device)
                _, val, _ = self.agent(obs_e, prof_e, self.hidden_states[e])
                values[e] = val.squeeze().item()
        return values

    def _ppo_update(self) -> dict:
        """Effectue les epochs de mise à jour PPO."""
        self.agent.train()

        metrics = {
            "policy_loss": 0.0, "value_loss": 0.0,
            "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0,
        }
        n_updates = 0

        for batch in self.buffer.get_batches(PPO_BATCH_SIZE, PPO_N_EPOCHS):
            batch_device = type(batch)(
                obs=batch.obs.to(self.device),
                actions=batch.actions.to(self.device),
                old_log_probs=batch.old_log_probs.to(self.device),
                advantages=batch.advantages.to(self.device),
                returns=batch.returns.to(self.device),
                opp_profiles=batch.opp_profiles.to(self.device),
                values=batch.values.to(self.device),
            )

            # Forward
            log_probs, values, entropy = self.agent.evaluate_actions(
                batch_device.obs,
                batch_device.actions,
                batch_device.opp_profiles,
            )

            # PPO Clipped Surrogate Loss
            ratio = torch.exp(log_probs - batch_device.old_log_probs)
            surr1 = ratio * batch_device.advantages
            surr2 = torch.clamp(ratio, 1 - PPO_CLIP_EPS, 1 + PPO_CLIP_EPS) * batch_device.advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value Loss (clipped)
            v_clipped = batch_device.values + torch.clamp(
                values - batch_device.values, -PPO_CLIP_EPS, PPO_CLIP_EPS
            )
            v_loss1 = F.mse_loss(values, batch_device.returns)
            v_loss2 = F.mse_loss(v_clipped, batch_device.returns)
            value_loss = torch.max(v_loss1, v_loss2)

            # Entropy bonus
            entropy_loss = -entropy.mean()

            # Total loss
            loss = (policy_loss
                    + PPO_VALUE_COEF * value_loss
                    + PPO_ENTROPY_COEF * entropy_loss)

            # GAIL reward bonus (optionnel)
            if self.gail is not None:
                obs_flat = batch_device.obs[:, -1, :]  # frame la plus récente
                gail_rew = self.gail.get_rewards(obs_flat, batch_device.actions)
                loss = loss - 0.1 * gail_rew.mean()

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.agent.parameters(), PPO_MAX_GRAD_NORM)
            self.optimizer.step()

            # Métriques
            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - torch.log(ratio)).mean().item()
                clip_frac = ((ratio - 1.0).abs() > PPO_CLIP_EPS).float().mean().item()
            metrics["policy_loss"] += policy_loss.item()
            metrics["value_loss"] += value_loss.item()
            metrics["entropy"] += entropy.mean().item()
            metrics["approx_kl"] += approx_kl
            metrics["clip_frac"] += clip_frac
            n_updates += 1

        if n_updates > 0:
            for k in metrics:
                metrics[k] /= n_updates

        return metrics

    def _reset_all_envs(self):
        """Reset tous les environnements et initialise les obs buffers."""
        for e, env in enumerate(self.envs):
            obs, _ = env.reset()
            self.obs_buffers[e] = obs
            self.hidden_states[e] = None

    def _log_metrics(self, metrics: dict, mean_rew: float,
                     mean_len: float, fps: float):
        if not self.writer:
            return
        s = self.global_step
        self.writer.add_scalar("ppo/policy_loss", metrics["policy_loss"], s)
        self.writer.add_scalar("ppo/value_loss", metrics["value_loss"], s)
        self.writer.add_scalar("ppo/entropy", metrics["entropy"], s)
        self.writer.add_scalar("ppo/approx_kl", metrics["approx_kl"], s)
        self.writer.add_scalar("ppo/clip_frac", metrics["clip_frac"], s)
        self.writer.add_scalar("rollout/mean_reward", mean_rew, s)
        self.writer.add_scalar("rollout/mean_ep_length", mean_len, s)
        self.writer.add_scalar("rollout/fps", fps, s)
        self.writer.add_scalar("rollout/episodes", self.episode_count, s)

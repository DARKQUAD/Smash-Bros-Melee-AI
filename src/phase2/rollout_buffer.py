"""
Rollout Buffer — Stockage des expériences pour PPO.
Compatible avec les LSTM states (sequence data).
"""

import numpy as np
import torch
from typing import Optional, Generator, NamedTuple

from config import (
    OBS_DIM, HISTORY_LEN, N_ACTIONS, OPP_EMBED_DIM,
    PPO_GAMMA, PPO_GAE_LAMBDA
)


class RolloutBatch(NamedTuple):
    obs: torch.Tensor           # (B, T, OBS_DIM)
    actions: torch.Tensor       # (B,)
    old_log_probs: torch.Tensor # (B,)
    advantages: torch.Tensor    # (B,)
    returns: torch.Tensor       # (B,)
    opp_profiles: torch.Tensor  # (B, OPP_EMBED_DIM)
    values: torch.Tensor        # (B,)


class RolloutBuffer:
    """
    Buffer circulaire pour stocker les rollouts PPO.
    Calcule GAE (Generalized Advantage Estimation) à la fin du rollout.
    """

    def __init__(self, buffer_size: int, n_envs: int = 1,
                 device: str = "cpu"):
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.device = device
        self.pos = 0
        self.full = False
        self._setup()

    def _setup(self):
        """Initialise les tenseurs du buffer."""
        n = self.buffer_size
        e = self.n_envs

        self.observations  = np.zeros((n, e, HISTORY_LEN, OBS_DIM), dtype=np.float32)
        self.actions       = np.zeros((n, e), dtype=np.int64)
        self.rewards       = np.zeros((n, e), dtype=np.float32)
        self.dones         = np.zeros((n, e), dtype=np.float32)
        self.values        = np.zeros((n, e), dtype=np.float32)
        self.log_probs     = np.zeros((n, e), dtype=np.float32)
        self.opp_profiles  = np.zeros((n, e, OPP_EMBED_DIM), dtype=np.float32)

        # Calculés à posteriori
        self.advantages    = np.zeros((n, e), dtype=np.float32)
        self.returns       = np.zeros((n, e), dtype=np.float32)

    def add(self, obs: np.ndarray, action: np.ndarray,
            reward: np.ndarray, done: np.ndarray,
            value: np.ndarray, log_prob: np.ndarray,
            opp_profile: Optional[np.ndarray] = None):
        """Ajoute une transition au buffer."""
        self.observations[self.pos] = obs
        self.actions[self.pos] = action
        self.rewards[self.pos] = reward
        self.dones[self.pos] = done
        self.values[self.pos] = value
        self.log_probs[self.pos] = log_prob
        if opp_profile is not None:
            self.opp_profiles[self.pos] = opp_profile

        self.pos = (self.pos + 1) % self.buffer_size
        if self.pos == 0:
            self.full = True

    def compute_returns_and_advantages(self, last_values: np.ndarray,
                                        last_dones: np.ndarray,
                                        gamma: float = PPO_GAMMA,
                                        gae_lambda: float = PPO_GAE_LAMBDA):
        """
        Calcule les retours et avantages GAE.
        Doit être appelé à la fin de chaque rollout.
        """
        n = self.buffer_size
        last_gae_lam = np.zeros(self.n_envs, dtype=np.float32)

        for step in reversed(range(n)):
            if step == n - 1:
                next_non_terminal = 1.0 - last_dones
                next_values = last_values
            else:
                next_non_terminal = 1.0 - self.dones[step + 1]
                next_values = self.values[step + 1]

            delta = (self.rewards[step]
                     + gamma * next_values * next_non_terminal
                     - self.values[step])

            last_gae_lam = (delta
                            + gamma * gae_lambda * next_non_terminal * last_gae_lam)
            self.advantages[step] = last_gae_lam

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int,
                    n_epochs: int) -> Generator[RolloutBatch, None, None]:
        """
        Génère des mini-batches mélangés pour les epochs PPO.
        """
        n = self.buffer_size
        total = n * self.n_envs

        # Aplatir (n_steps, n_envs, ...) → (total, ...)
        obs_flat      = self.observations.reshape(total, HISTORY_LEN, OBS_DIM)
        actions_flat  = self.actions.reshape(total)
        lp_flat       = self.log_probs.reshape(total)
        adv_flat      = self.advantages.reshape(total)
        ret_flat      = self.returns.reshape(total)
        val_flat      = self.values.reshape(total)
        prof_flat     = self.opp_profiles.reshape(total, OPP_EMBED_DIM)

        # Normaliser les avantages
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

        for _ in range(n_epochs):
            perm = np.random.permutation(total)
            for start in range(0, total, batch_size):
                idx = perm[start:start + batch_size]
                yield RolloutBatch(
                    obs=torch.tensor(obs_flat[idx], dtype=torch.float32),
                    actions=torch.tensor(actions_flat[idx], dtype=torch.long),
                    old_log_probs=torch.tensor(lp_flat[idx], dtype=torch.float32),
                    advantages=torch.tensor(adv_flat[idx], dtype=torch.float32),
                    returns=torch.tensor(ret_flat[idx], dtype=torch.float32),
                    opp_profiles=torch.tensor(prof_flat[idx], dtype=torch.float32),
                    values=torch.tensor(val_flat[idx], dtype=torch.float32),
                )

    def reset(self):
        self.pos = 0
        self.full = False
        self._setup()

    @property
    def size(self) -> int:
        return self.buffer_size if self.full else self.pos

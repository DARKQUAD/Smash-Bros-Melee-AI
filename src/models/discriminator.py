"""
GAIL Discriminator — Distingue comportement expert vs agent.
Fournit des récompenses implicites basées sur la similarité avec un humain expert.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

from config import OBS_DIM, N_ACTIONS


class GAILDiscriminator(nn.Module):
    """
    Discriminateur GAIL: D(s, a) → P(expert | s, a)
    - D proche de 1 → comportement similaire à l'expert
    - D proche de 0 → comportement de l'agent naïf
    Récompense GAIL: r = -log(1 - D(s, a)) ou log(D(s, a))
    """

    def __init__(self, obs_dim: int = OBS_DIM, action_dim: int = N_ACTIONS):
        super().__init__()
        input_dim = obs_dim + action_dim

        self.trunk = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.Tanh(),
            nn.Linear(256, 256),
            nn.Tanh(),
            nn.Linear(256, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

        # Couche de normalisation des entrées
        self.input_norm = nn.LayerNorm(input_dim)

        # Initialisation des poids
        for layer in self.trunk:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.constant_(layer.bias, 0.0)

    def forward(self, obs: torch.Tensor,
                action_onehot: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (B, OBS_DIM) — observation de la frame courante
            action_onehot: (B, N_ACTIONS) — action one-hot encodée
        Returns:
            prob: (B, 1) — probabilité que ce soit un expert
        """
        x = torch.cat([obs, action_onehot], dim=-1)
        x = self.input_norm(x)
        logit = self.trunk(x)
        return torch.sigmoid(logit)

    def gail_reward(self, obs: torch.Tensor,
                    action_onehot: torch.Tensor) -> torch.Tensor:
        """
        Récompense intrinsèque GAIL.
        r = -log(1 - D(s,a)) encourage l'agent à "tromper" le discriminateur.
        """
        with torch.no_grad():
            D = self.forward(obs, action_onehot)
            reward = -torch.log(1.0 - D + 1e-8)
        return reward

    def compute_gradient_penalty(self, expert_obs: torch.Tensor,
                                  expert_actions: torch.Tensor,
                                  agent_obs: torch.Tensor,
                                  agent_actions: torch.Tensor) -> torch.Tensor:
        """
        Gradient penalty pour stabiliser l'entraînement (WGAN-GP style).
        """
        alpha = torch.rand(expert_obs.size(0), 1, device=expert_obs.device)
        interp_obs = (alpha * expert_obs + (1 - alpha) * agent_obs).requires_grad_(True)
        interp_act = (alpha * expert_actions + (1 - alpha) * agent_actions).requires_grad_(True)

        D_interp = self.forward(interp_obs, interp_act)
        grads = torch.autograd.grad(
            outputs=D_interp, inputs=[interp_obs, interp_act],
            grad_outputs=torch.ones_like(D_interp),
            create_graph=True, retain_graph=True
        )
        grad_norm = torch.cat([g.reshape(g.size(0), -1) for g in grads], dim=1).norm(2, dim=1)
        return ((grad_norm - 1.0) ** 2).mean()


class GAILTrainer:
    """
    Entraîne le discriminateur GAIL en parallèle avec PPO.
    Alterne entre mise à jour du discriminateur et récompense pour l'agent.
    """

    def __init__(self, discriminator: GAILDiscriminator,
                 lr: float = 1e-4, gp_lambda: float = 10.0):
        self.disc = discriminator
        self.optimizer = torch.optim.Adam(discriminator.parameters(), lr=lr)
        self.gp_lambda = gp_lambda
        self.device = next(discriminator.parameters()).device

    def update_discriminator(self,
                              expert_obs: torch.Tensor,
                              expert_actions: torch.Tensor,
                              agent_obs: torch.Tensor,
                              agent_actions: torch.Tensor) -> dict:
        """
        Met à jour le discriminateur pour mieux distinguer expert vs agent.
        Returns: dictionnaire de métriques
        """
        # One-hot encoding des actions
        B = expert_obs.size(0)
        expert_act_oh = F.one_hot(expert_actions.long(), N_ACTIONS).float()
        agent_act_oh = F.one_hot(agent_actions.long(), N_ACTIONS).float()

        # Prédictions du discriminateur
        D_expert = self.disc(expert_obs, expert_act_oh)
        D_agent = self.disc(agent_obs, agent_act_oh)

        # Loss BCE: expert → 1, agent → 0
        expert_loss = F.binary_cross_entropy(D_expert, torch.ones_like(D_expert))
        agent_loss = F.binary_cross_entropy(D_agent, torch.zeros_like(D_agent))

        # Gradient penalty
        gp = self.disc.compute_gradient_penalty(
            expert_obs, expert_act_oh, agent_obs, agent_act_oh
        )

        total_loss = expert_loss + agent_loss + self.gp_lambda * gp

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.disc.parameters(), 5.0)
        self.optimizer.step()

        return {
            "disc/expert_loss": expert_loss.item(),
            "disc/agent_loss": agent_loss.item(),
            "disc/gp": gp.item(),
            "disc/D_expert_mean": D_expert.mean().item(),
            "disc/D_agent_mean": D_agent.mean().item(),
        }

    def get_rewards(self, agent_obs: torch.Tensor,
                    agent_actions: torch.Tensor) -> torch.Tensor:
        """Récompenses GAIL pour un batch d'expériences agent."""
        act_oh = F.one_hot(agent_actions.long(), N_ACTIONS).float()
        return self.disc.gail_reward(agent_obs, act_oh).squeeze(-1)

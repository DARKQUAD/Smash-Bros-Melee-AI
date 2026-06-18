"""
MeleeAgent — Réseau de neurones principal.
Architecture : Encodeur Spatial → LSTM → Policy Head + Value Head.
Compatible Actor-Critic (PPO) et Behavioral Cloning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import numpy as np
from typing import Optional, Tuple, Dict

from config import (
    OBS_DIM, HISTORY_LEN, N_ACTIONS,
    SPATIAL_DIM, LSTM_HIDDEN, LSTM_LAYERS, OPP_EMBED_DIM
)


class SpatialEncoder(nn.Module):
    """
    Encode chaque frame individuelle en vecteur dense.
    Applied frame-by-frame avant le LSTM.
    """
    def __init__(self, input_dim: int = OBS_DIM, output_dim: int = SPATIAL_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, output_dim),
            nn.LayerNorm(output_dim),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., OBS_DIM) → (..., SPATIAL_DIM)"""
        return self.net(x)


class TemporalEncoder(nn.Module):
    """
    LSTM qui capture les patterns temporels sur la fenêtre d'historique.
    """
    def __init__(self, input_dim: int = SPATIAL_DIM,
                 hidden_dim: int = LSTM_HIDDEN,
                 n_layers: int = LSTM_LAYERS):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=0.1 if n_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor,
                hidden: Optional[Tuple] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        x: (B, T, SPATIAL_DIM)
        Returns: h_t (B, LSTM_HIDDEN), new_hidden
        """
        out, new_hidden = self.lstm(x, hidden)
        h_t = out[:, -1, :]  # dernier état temporel
        return h_t, new_hidden

    def init_hidden(self, batch_size: int,
                    device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h = torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device)
        c = torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device)
        return (h, c)


class OpponentEncoder(nn.Module):
    """
    Encode le profil adversaire (128-dim) en embedding pour la policy.
    Permet à l'agent d'adapter son comportement selon l'adversaire.
    """
    def __init__(self, profile_dim: int = OPP_EMBED_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(profile_dim, 256),
            nn.ReLU(),
            nn.Linear(256, profile_dim),
            nn.LayerNorm(profile_dim),
            nn.ReLU(),
        )

    def forward(self, profile: torch.Tensor) -> torch.Tensor:
        """profile: (B, OPP_EMBED_DIM) → (B, OPP_EMBED_DIM)"""
        return self.net(profile)


class PolicyHead(nn.Module):
    """Actor Head — produit la distribution sur les actions."""
    def __init__(self, input_dim: int, n_actions: int = N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.action_head = nn.Linear(128, n_actions)
        # Initialisation orthogonale pour PPO
        nn.init.orthogonal_(self.action_head.weight, gain=0.01)
        nn.init.constant_(self.action_head.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits (B, N_ACTIONS)"""
        return self.action_head(self.net(x))


class ValueHead(nn.Module):
    """Critic Head — estime la valeur d'état V(s) pour PPO."""
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        nn.init.orthogonal_(self.net[-1].weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns V(s) (B, 1)"""
        return self.net(x)


class MeleeAgent(nn.Module):
    """
    Agent principal — architecture Actor-Critic pour PPO et BC.

    Flux: obs_seq → SpatialEncoder (par frame) → LSTM → [fused avec opp_embed]
          → PolicyHead (logits) + ValueHead (V(s))
    """

    def __init__(self,
                 obs_dim: int = OBS_DIM,
                 history_len: int = HISTORY_LEN,
                 n_actions: int = N_ACTIONS,
                 opp_embed_dim: int = OPP_EMBED_DIM):
        super().__init__()

        self.obs_dim = obs_dim
        self.history_len = history_len
        self.n_actions = n_actions

        # Blocs principaux
        self.spatial_enc = SpatialEncoder(obs_dim, SPATIAL_DIM)
        self.temporal_enc = TemporalEncoder(SPATIAL_DIM, LSTM_HIDDEN, LSTM_LAYERS)
        self.opp_enc = OpponentEncoder(opp_embed_dim)

        # Têtes
        fused_dim = LSTM_HIDDEN + opp_embed_dim
        self.policy = PolicyHead(fused_dim, n_actions)
        self.value = ValueHead(fused_dim)

    def forward(self,
                obs_seq: torch.Tensor,
                opp_profile: Optional[torch.Tensor] = None,
                hidden: Optional[Tuple] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, Tuple]:
        """
        Args:
            obs_seq: (B, T, OBS_DIM) — séquence d'observations
            opp_profile: (B, OPP_EMBED_DIM) — profil adversaire (zeros si absent)
            hidden: état hidden LSTM précédent

        Returns:
            logits: (B, N_ACTIONS)
            value:  (B, 1)
            new_hidden: tuple LSTM
        """
        B, T, D = obs_seq.shape
        device = obs_seq.device

        # Encodage spatial frame par frame
        spatial = self.spatial_enc(obs_seq.reshape(B * T, D))
        spatial = spatial.reshape(B, T, SPATIAL_DIM)

        # Encodage temporel
        if hidden is None:
            hidden = self.temporal_enc.init_hidden(B, device)
        h_t, new_hidden = self.temporal_enc(spatial, hidden)

        # Encodage adversaire
        if opp_profile is None:
            opp_profile = torch.zeros(B, OPP_EMBED_DIM, device=device)
        opp_embed = self.opp_enc(opp_profile)

        # Fusion
        fused = torch.cat([h_t, opp_embed], dim=-1)

        # Sorties
        logits = self.policy(fused)
        value = self.value(fused)

        return logits, value, new_hidden

    def get_action(self,
                   obs_seq: torch.Tensor,
                   opp_profile: Optional[torch.Tensor] = None,
                   hidden: Optional[Tuple] = None,
                   deterministic: bool = False
                   ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple]:
        """
        Sélectionne une action depuis la distribution.
        Returns: (action, log_prob, value, new_hidden)
        """
        logits, value, new_hidden = self.forward(obs_seq, opp_profile, hidden)
        dist = Categorical(logits=logits)

        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        return action, log_prob, value, new_hidden

    def evaluate_actions(self,
                         obs_seq: torch.Tensor,
                         actions: torch.Tensor,
                         opp_profile: Optional[torch.Tensor] = None,
                         hidden: Optional[Tuple] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Évalue des actions pour la mise à jour PPO.
        Returns: (log_probs, values, entropy)
        """
        logits, values, _ = self.forward(obs_seq, opp_profile, hidden)
        dist = Categorical(logits=logits)

        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_probs, values.squeeze(-1), entropy

    def save(self, path: str):
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "obs_dim": self.obs_dim,
                "history_len": self.history_len,
                "n_actions": self.n_actions,
            }
        }, path)
        print(f"[Agent] Modèle sauvegardé → {path}")

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> 'MeleeAgent':
        ckpt = torch.load(path, map_location=device)
        cfg = ckpt.get("config", {})
        agent = cls(**cfg)
        agent.load_state_dict(ckpt["state_dict"])
        agent.eval()
        print(f"[Agent] Modèle chargé ← {path}")
        return agent

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

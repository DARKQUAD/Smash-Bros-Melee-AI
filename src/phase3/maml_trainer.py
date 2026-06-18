"""
MAML Trainer — Model-Agnostic Meta-Learning pour la contre-adaptation.
L'agent apprend à s'adapter rapidement à n'importe quel adversaire en K gradient steps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, grad
import numpy as np
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
import copy
import logging
from pathlib import Path

from config import (
    MAML_INNER_LR, MAML_OUTER_LR, MAML_INNER_STEPS,
    MAML_TASKS_PER_BATCH, MAML_META_EPOCHS,
    CHECKPOINTS_DIR, LOGS_DIR, OPP_EMBED_DIM
)
from src.models.network import MeleeAgent

logger = logging.getLogger(__name__)


@dataclass
class AdaptationTask:
    """Une tâche d'adaptation MAML = un adversaire spécifique."""
    player_id:   str
    support_obs:      torch.Tensor   # (N_support, T, D) — frames d'adaptation
    support_actions:  torch.Tensor   # (N_support,)
    support_profile:  torch.Tensor   # (N_support, P) — profil adversaire
    query_obs:        torch.Tensor   # (N_query, T, D) — frames d'évaluation
    query_actions:    torch.Tensor   # (N_query,)
    query_profile:    torch.Tensor   # (N_query, P)


class MAMLTrainer:
    """
    MAML (Finn et al., 2017) adapté à Melee.

    L'idée: les paramètres θ du réseau sont optimisés pour
    pouvoir s'adapter à un nouvel adversaire en seulement K gradient steps.

    Meta-objectif: min_θ Σ_task L(θ - α·∇L(θ, support), query)
    """

    def __init__(self, agent: MeleeAgent,
                 inner_lr:  float = MAML_INNER_LR,
                 outer_lr:  float = MAML_OUTER_LR,
                 inner_steps: int = MAML_INNER_STEPS,
                 device: str = "auto"):

        self.agent = agent
        self.inner_lr = inner_lr
        self.inner_steps = inner_steps
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
            if device == "auto" else device
        )
        self.agent.to(self.device)
        self.meta_optimizer = torch.optim.Adam(
            agent.parameters(), lr=outer_lr
        )

        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(str(LOGS_DIR / "tensorboard" / "maml"))
        except Exception:
            self.writer = None

        self.global_step = 0

    # ===================================================================
    # ADAPTATION RAPIDE (à utiliser en jeu)
    # ===================================================================

    def adapt(self, support_obs: torch.Tensor,
              support_actions: torch.Tensor,
              support_profile: torch.Tensor,
              n_steps: int = None) -> Dict[str, torch.Tensor]:
        """
        Inner loop: adapte les paramètres à un adversaire spécifique.
        Utilisé au début d'un match (en ligne, pas de backward sur les meta-params).

        Args:
            support_obs:     (N, T, D) — observations du début de match
            support_actions: (N,) — actions expert correspondantes
            support_profile: (N, P) — profil adversaire
            n_steps: nombre de gradient steps (défaut: MAML_INNER_STEPS)

        Returns: dictionnaire de paramètres adaptés
        """
        n_steps = n_steps or self.inner_steps
        device = self.device

        support_obs     = support_obs.to(device)
        support_actions = support_actions.to(device)
        support_profile = support_profile.to(device)

        # Copier les paramètres pour ne pas modifier l'agent original
        fast_params = {
            k: v.clone().requires_grad_(True)
            for k, v in self.agent.named_parameters()
        }

        for step in range(n_steps):
            # Forward avec fast_params
            logits, values, _ = functional_call(
                self.agent, fast_params,
                (support_obs, support_profile)
            )

            # Behavioral cloning loss sur les données support
            loss = F.cross_entropy(logits, support_actions)

            # Gradient manual (first-order MAML pour la vitesse)
            grads = torch.autograd.grad(
                loss, fast_params.values(),
                create_graph=False, retain_graph=False,
                allow_unused=True
            )

            # Update fast_params
            fast_params = {
                k: v - self.inner_lr * (g if g is not None else torch.zeros_like(v))
                for (k, v), g in zip(fast_params.items(), grads)
            }

        logger.debug(f"[MAML] Adaptation en {n_steps} steps terminée.")
        return fast_params

    def forward_with_adapted_params(self,
                                    fast_params: Dict[str, torch.Tensor],
                                    obs_seq: torch.Tensor,
                                    opp_profile: torch.Tensor,
                                    hidden: Optional[Tuple] = None):
        """Forward pass avec les paramètres adaptés."""
        return functional_call(
            self.agent, fast_params, (obs_seq, opp_profile, hidden)
        )

    # ===================================================================
    # META-TRAINING (offline)
    # ===================================================================

    def meta_train(self, tasks: List[AdaptationTask],
                   n_epochs: int = MAML_META_EPOCHS,
                   tasks_per_batch: int = MAML_TASKS_PER_BATCH) -> MeleeAgent:
        """
        Outer loop: meta-optimise les paramètres de base sur un pool de tâches.
        """
        logger.info(f"[MAML] Meta-training: {len(tasks)} tâches | "
                    f"{n_epochs} epochs | {tasks_per_batch} tasks/batch")

        best_loss = float('inf')

        for epoch in range(1, n_epochs + 1):
            # Sélection aléatoire des tâches du batch
            batch_idxs = np.random.choice(len(tasks), size=min(tasks_per_batch, len(tasks)),
                                          replace=False)
            batch_tasks = [tasks[i] for i in batch_idxs]

            meta_loss = self._meta_batch_update(batch_tasks)

            if epoch % 10 == 0:
                logger.info(f"[MAML] Epoch {epoch:4d}/{n_epochs} | "
                            f"Meta-Loss: {meta_loss:.4f}")
                if self.writer:
                    self.writer.add_scalar("maml/meta_loss", meta_loss, epoch)

            if meta_loss < best_loss:
                best_loss = meta_loss
                best_path = str(CHECKPOINTS_DIR / "maml_best.pt")
                self.agent.save(best_path)

            if epoch % 50 == 0:
                ckpt_path = str(CHECKPOINTS_DIR / f"maml_epoch{epoch}.pt")
                self.agent.save(ckpt_path)

        if self.writer:
            self.writer.close()

        return self.agent

    def _meta_batch_update(self, tasks: List[AdaptationTask]) -> float:
        """Calcule et applique un meta-gradient sur un batch de tâches."""
        self.meta_optimizer.zero_grad()
        total_meta_loss = torch.tensor(0.0, device=self.device)

        for task in tasks:
            # Inner loop (avec create_graph=True pour second-order MAML)
            fast_params = self._inner_loop(task)

            # Outer loss sur les données query
            query_obs     = task.query_obs.to(self.device)
            query_actions = task.query_actions.to(self.device)
            query_profile = task.query_profile.to(self.device)

            logits, _, _ = functional_call(
                self.agent, fast_params,
                (query_obs, query_profile)
            )
            query_loss = F.cross_entropy(logits, query_actions)
            total_meta_loss = total_meta_loss + query_loss

        total_meta_loss = total_meta_loss / len(tasks)
        total_meta_loss.backward()

        # Clip grad
        nn.utils.clip_grad_norm_(self.agent.parameters(), 5.0)
        self.meta_optimizer.step()

        return total_meta_loss.item()

    def _inner_loop(self, task: AdaptationTask,
                    create_graph: bool = True) -> Dict[str, torch.Tensor]:
        """Inner loop avec support de second-order gradient."""
        support_obs     = task.support_obs.to(self.device)
        support_actions = task.support_actions.to(self.device)
        support_profile = task.support_profile.to(self.device)

        fast_params = dict(self.agent.named_parameters())

        for _ in range(self.inner_steps):
            logits, _, _ = functional_call(
                self.agent, fast_params,
                (support_obs, support_profile)
            )
            loss = F.cross_entropy(logits, support_actions)
            grads = torch.autograd.grad(
                loss, fast_params.values(),
                create_graph=create_graph,
                retain_graph=True,
                allow_unused=True
            )
            fast_params = {
                k: v - self.inner_lr * (g if g is not None else torch.zeros_like(v))
                for (k, v), g in zip(fast_params.items(), grads)
            }

        return fast_params

    @staticmethod
    def build_task_from_profile(profile, replay_buffer,
                                n_support: int = 64,
                                n_query: int = 32) -> Optional[AdaptationTask]:
        """
        Construit une AdaptationTask depuis un profil joueur et son replay buffer.
        """
        if len(replay_buffer) < n_support + n_query:
            return None

        all_obs, all_actions, all_profiles = replay_buffer.sample(n_support + n_query)
        support = AdaptationTask(
            player_id=profile.player_id,
            support_obs=all_obs[:n_support],
            support_actions=all_actions[:n_support],
            support_profile=all_profiles[:n_support],
            query_obs=all_obs[n_support:],
            query_actions=all_actions[n_support:],
            query_profile=all_profiles[n_support:],
        )
        return support

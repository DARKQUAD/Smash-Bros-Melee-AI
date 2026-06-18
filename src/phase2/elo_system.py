"""
ELO System — Système ELO interne pour le Self-Play (MODE 2).
Implémente PFSP (Prioritized Fictitious Self-Play) pour une progression optimale.
"""

import json
import os
import shutil
import numpy as np
from pathlib import Path
from typing import Dict, Optional, List, Tuple
from dataclasses import dataclass, field, asdict
import logging
import time

import torch

from config import (
    ELO_INITIAL, ELO_K_FACTOR, ELO_MAX_POOL_SIZE,
    PFSP_TEMPERATURE, ELO_POOL_DIR, CHECKPOINTS_DIR
)

logger = logging.getLogger(__name__)


@dataclass
class CheckpointRecord:
    """Enregistrement d'un checkpoint dans le pool ELO."""
    checkpoint_id: str
    elo: float = ELO_INITIAL
    wins: int = 0
    losses: int = 0
    draws: int = 0
    created_at: float = field(default_factory=time.time)
    games_played: int = 0

    @property
    def win_rate(self) -> float:
        total = self.wins + self.losses + self.draws
        return self.wins / total if total > 0 else 0.5


class ELOSystem:
    """
    Système ELO interne pour le self-play.

    Fonctionnalités :
    - Gestion d'un pool de checkpoints avec scores ELO
    - PFSP : sélection d'adversaires légèrement supérieurs
    - Sauvegarde/chargement automatique du pool
    - Éviction des checkpoints trop faibles (maintain pool size)
    """

    def __init__(self, pool_dir: Path = ELO_POOL_DIR,
                 k_factor: float = ELO_K_FACTOR,
                 max_pool_size: int = ELO_MAX_POOL_SIZE):
        self.pool_dir = Path(pool_dir)
        self.pool_dir.mkdir(parents=True, exist_ok=True)
        self.k_factor = k_factor
        self.max_pool_size = max_pool_size

        self.records: Dict[str, CheckpointRecord] = {}
        self._load_pool_index()

        # ID spécial pour l'agent courant (en entraînement)
        self.CURRENT_ID = "current"
        if self.CURRENT_ID not in self.records:
            self.records[self.CURRENT_ID] = CheckpointRecord(
                checkpoint_id=self.CURRENT_ID,
                elo=ELO_INITIAL
            )

    # ===================================================================
    # GESTION DU POOL
    # ===================================================================

    def add_checkpoint(self, model, checkpoint_id: str) -> str:
        """
        Sauvegarde un checkpoint et l'ajoute au pool ELO.
        Si le pool est plein, évince le checkpoint le plus faible.
        Returns: chemin du fichier checkpoint.
        """
        path = str(self.pool_dir / f"{checkpoint_id}.pt")
        model.save(path)

        # Hérite de l'ELO courant pour démarrer au même niveau
        current_elo = self.records.get(self.CURRENT_ID, CheckpointRecord(self.CURRENT_ID)).elo
        self.records[checkpoint_id] = CheckpointRecord(
            checkpoint_id=checkpoint_id,
            elo=current_elo,
        )

        logger.info(f"[ELO] Checkpoint ajouté: {checkpoint_id} (ELO={current_elo:.0f})")

        # Éviction si pool plein (garder les meilleurs)
        pool_ids = [k for k in self.records if k != self.CURRENT_ID]
        if len(pool_ids) > self.max_pool_size:
            self._evict_weakest()

        self._save_pool_index()
        return path

    def load_checkpoint(self, checkpoint_id: str, agent_class) -> object:
        """Charge un checkpoint depuis le pool."""
        path = str(self.pool_dir / f"{checkpoint_id}.pt")
        if not Path(path).exists():
            # Fallback vers CURRENT si pas trouvé
            path = str(CHECKPOINTS_DIR / "ppo_latest.pt")
        return agent_class.load(path)

    def _evict_weakest(self):
        """Retire le checkpoint avec le plus faible ELO du pool."""
        pool_ids = [k for k in self.records if k != self.CURRENT_ID]
        if not pool_ids:
            return
        weakest = min(pool_ids, key=lambda k: self.records[k].elo)
        ckpt_path = self.pool_dir / f"{weakest}.pt"
        if ckpt_path.exists():
            ckpt_path.unlink()
        del self.records[weakest]
        logger.info(f"[ELO] Checkpoint évincé: {weakest}")

    # ===================================================================
    # MISE À JOUR ELO
    # ===================================================================

    def update(self, winner_id: str, loser_id: str,
               score: float = 1.0) -> Tuple[float, float]:
        """
        Met à jour les scores ELO après un match.
        score: 1.0=victoire, 0.5=nul, 0.0=défaite

        Returns: (new_elo_winner, new_elo_loser)
        """
        if winner_id not in self.records:
            self.records[winner_id] = CheckpointRecord(winner_id)
        if loser_id not in self.records:
            self.records[loser_id] = CheckpointRecord(loser_id)

        elo_w = self.records[winner_id].elo
        elo_l = self.records[loser_id].elo

        # Probabilité de victoire attendue
        expected_w = 1.0 / (1.0 + 10.0 ** ((elo_l - elo_w) / 400.0))
        expected_l = 1.0 - expected_w

        # Mise à jour ELO
        self.records[winner_id].elo += self.k_factor * (score - expected_w)
        self.records[loser_id].elo += self.k_factor * ((1 - score) - expected_l)

        # Statistiques
        if score >= 0.75:
            self.records[winner_id].wins += 1
            self.records[loser_id].losses += 1
        elif score <= 0.25:
            self.records[winner_id].losses += 1
            self.records[loser_id].wins += 1
        else:
            self.records[winner_id].draws += 1
            self.records[loser_id].draws += 1

        self.records[winner_id].games_played += 1
        self.records[loser_id].games_played += 1

        self._save_pool_index()

        return self.records[winner_id].elo, self.records[loser_id].elo

    # ===================================================================
    # SÉLECTION D'ADVERSAIRE (PFSP)
    # ===================================================================

    def sample_opponent(self, current_id: str = "current") -> str:
        """
        Sélectionne un adversaire via PFSP.
        Priorité aux adversaires de niveau similaire (légèrement supérieur).
        """
        pool_ids = [k for k in self.records if k != current_id]
        if not pool_ids:
            return current_id  # se battre contre soi-même si pool vide

        current_elo = self.records.get(current_id,
                                       CheckpointRecord(current_id)).elo

        # Poids PFSP : exponentiel décroissant avec la différence d'ELO
        weights = {}
        for cid in pool_ids:
            diff = self.records[cid].elo - current_elo
            # Légèrement favoriser les adversaires supérieurs (+50 ELO)
            weight = np.exp(-(diff - 50.0) ** 2 / (2 * PFSP_TEMPERATURE ** 2))
            weights[cid] = max(weight, 1e-6)

        total = sum(weights.values())
        probs = [weights[cid] / total for cid in pool_ids]

        return np.random.choice(pool_ids, p=probs)

    # ===================================================================
    # STATS & AFFICHAGE
    # ===================================================================

    def get_leaderboard(self) -> List[CheckpointRecord]:
        """Retourne le classement ELO trié."""
        return sorted(self.records.values(), key=lambda r: r.elo, reverse=True)

    def print_leaderboard(self):
        """Affiche le classement dans la console."""
        board = self.get_leaderboard()
        print("\n" + "═" * 60)
        print(f"{'CLASSEMENT ELO':^60}")
        print("═" * 60)
        print(f"{'Rank':<5} {'ID':<20} {'ELO':>6} {'W/L/D':<12} {'WR':>6}")
        print("─" * 60)
        for i, rec in enumerate(board, 1):
            wld = f"{rec.wins}/{rec.losses}/{rec.draws}"
            wr = f"{rec.win_rate:.1%}"
            marker = " ★" if rec.checkpoint_id == self.CURRENT_ID else ""
            print(f"{i:<5} {rec.checkpoint_id:<20} {rec.elo:>6.0f} {wld:<12} {wr:>6}{marker}")
        print("═" * 60 + "\n")

    # ===================================================================
    # PERSISTANCE
    # ===================================================================

    def _save_pool_index(self):
        idx_path = self.pool_dir / "pool_index.json"
        data = {k: asdict(v) for k, v in self.records.items()}
        with open(idx_path, 'w') as f:
            json.dump(data, f, indent=2)

    def _load_pool_index(self):
        idx_path = self.pool_dir / "pool_index.json"
        if not idx_path.exists():
            return
        with open(idx_path) as f:
            data = json.load(f)
        for k, v in data.items():
            self.records[k] = CheckpointRecord(**v)
        logger.info(f"[ELO] Pool chargé: {len(self.records)} checkpoints")

    @property
    def current_elo(self) -> float:
        return self.records.get(self.CURRENT_ID, CheckpointRecord(self.CURRENT_ID)).elo

    @property
    def pool_size(self) -> int:
        return len([k for k in self.records if k != self.CURRENT_ID])

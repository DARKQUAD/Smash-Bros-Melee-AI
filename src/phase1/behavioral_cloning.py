"""
Behavioral Cloning Trainer — Phase 1.
Entraîne l'agent par imitation supervisée sur des replays experts.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
from typing import Optional
import logging
from tqdm import tqdm

try:
    from torch.utils.tensorboard import SummaryWriter
    TB_AVAILABLE = True
except ImportError:
    TB_AVAILABLE = False

from config import (
    BC_EPOCHS, BC_BATCH_SIZE, BC_LR, BC_WEIGHT_DECAY, BC_VAL_SPLIT,
    CHECKPOINTS_DIR, LOGS_DIR, OPP_EMBED_DIM
)
from src.models.network import MeleeAgent

logger = logging.getLogger(__name__)


class BehavioralCloningTrainer:
    """
    Entraîne l'agent par maximum de vraisemblance sur les actions humaines.
    Perte = Cross-Entropy(π(s), a_expert)
    """

    def __init__(self, agent: MeleeAgent,
                 device: str = "auto",
                 use_tensorboard: bool = True):
        self.agent = agent
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
            if device == "auto" else device
        )
        self.agent.to(self.device)

        self.optimizer = torch.optim.AdamW(
            agent.parameters(),
            lr=BC_LR,
            weight_decay=BC_WEIGHT_DECAY
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=BC_EPOCHS, eta_min=1e-6
        )

        # Logging
        self.writer = None
        if use_tensorboard and TB_AVAILABLE:
            log_dir = str(LOGS_DIR / "tensorboard" / "bc")
            self.writer = SummaryWriter(log_dir)
            logger.info(f"TensorBoard: {log_dir}")

        self.global_step = 0
        self.best_val_acc = 0.0

    def train(self, h5_path: str,
              epochs: int = BC_EPOCHS,
              batch_size: int = BC_BATCH_SIZE,
              val_split: float = BC_VAL_SPLIT) -> MeleeAgent:
        """
        Lance l'entraînement BC complet.
        Returns: l'agent entraîné.
        """
        from src.phase1.data_processor import BCDataset

        # Charger les datasets
        train_ds = BCDataset(h5_path, split="train", val_split=val_split)
        val_ds = BCDataset(h5_path, split="val", val_split=val_split)

        train_loader = DataLoader(
            train_ds, batch_size=batch_size,
            shuffle=True, num_workers=2, pin_memory=True
        )
        val_loader = DataLoader(
            val_ds, batch_size=batch_size * 2,
            shuffle=False, num_workers=2, pin_memory=True
        )

        logger.info(f"[BC] Entraînement: {len(train_ds)} samples | "
                    f"Validation: {len(val_ds)} samples")
        logger.info(f"[BC] Device: {self.device} | "
                    f"Params: {self.agent.count_parameters():,}")

        for epoch in range(1, epochs + 1):
            # Train
            train_loss, train_acc = self._train_epoch(train_loader)

            # Validation
            val_loss, val_acc = self._val_epoch(val_loader)

            # Scheduler
            self.scheduler.step()

            # Logging
            self._log(epoch, train_loss, train_acc, val_loss, val_acc)

            # Sauvegarde du meilleur modèle
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                best_path = str(CHECKPOINTS_DIR / "bc_best.pt")
                self.agent.save(best_path)
                logger.info(f"[BC] ✓ Nouveau meilleur modèle: val_acc={val_acc:.3f}")

            if epoch % 10 == 0:
                ckpt_path = str(CHECKPOINTS_DIR / f"bc_epoch{epoch}.pt")
                self.agent.save(ckpt_path)

        if self.writer:
            self.writer.close()

        # Charger le meilleur modèle
        best_path = str(CHECKPOINTS_DIR / "bc_best.pt")
        if Path(best_path).exists():
            self.agent = MeleeAgent.load(best_path, str(self.device))

        return self.agent

    def _train_epoch(self, loader: DataLoader) -> tuple:
        self.agent.train()
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for obs_seq, actions in tqdm(loader, desc="  Train", leave=False):
            obs_seq = obs_seq.to(self.device)
            actions = actions.to(self.device)
            B = obs_seq.size(0)

            # Profil adversaire neutre (inconnu en BC)
            opp_profile = torch.zeros(B, OPP_EMBED_DIM, device=self.device)

            # Forward
            logits, _, _ = self.agent(obs_seq, opp_profile)

            # Cross-Entropy loss
            loss = F.cross_entropy(logits, actions)

            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
            self.optimizer.step()

            # Métriques
            preds = logits.argmax(dim=-1)
            total_correct += (preds == actions).sum().item()
            total_loss += loss.item() * B
            total_samples += B
            self.global_step += 1

        return total_loss / total_samples, total_correct / total_samples

    @torch.no_grad()
    def _val_epoch(self, loader: DataLoader) -> tuple:
        self.agent.eval()
        total_loss, total_correct, total_samples = 0.0, 0, 0

        for obs_seq, actions in loader:
            obs_seq = obs_seq.to(self.device)
            actions = actions.to(self.device)
            B = obs_seq.size(0)
            opp_profile = torch.zeros(B, OPP_EMBED_DIM, device=self.device)

            logits, _, _ = self.agent(obs_seq, opp_profile)
            loss = F.cross_entropy(logits, actions)

            preds = logits.argmax(dim=-1)
            total_correct += (preds == actions).sum().item()
            total_loss += loss.item() * B
            total_samples += B

        return total_loss / total_samples, total_correct / total_samples

    def _log(self, epoch, t_loss, t_acc, v_loss, v_acc):
        lr = self.optimizer.param_groups[0]['lr']
        logger.info(
            f"[BC] Epoch {epoch:3d} | "
            f"Loss: {t_loss:.4f}/{v_loss:.4f} | "
            f"Acc: {t_acc:.3f}/{v_acc:.3f} | "
            f"LR: {lr:.2e}"
        )
        if self.writer:
            self.writer.add_scalars("bc/loss", {"train": t_loss, "val": v_loss}, epoch)
            self.writer.add_scalars("bc/accuracy", {"train": t_acc, "val": v_acc}, epoch)
            self.writer.add_scalar("bc/lr", lr, epoch)

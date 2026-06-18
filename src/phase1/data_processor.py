"""
Data Processor — Parsing et prétraitement des replays Slippi (.slp).
Convertit les replays bruts en dataset (observation, action) pour le Behavioral Cloning.
"""

import os
import json
import numpy as np
import h5py
from pathlib import Path
from typing import List, Tuple, Optional, Iterator
from collections import deque
from tqdm import tqdm
import logging

try:
    import melee
    MELEE_AVAILABLE = True
except ImportError:
    MELEE_AVAILABLE = False

from config import (
    OBS_DIM, HISTORY_LEN, N_ACTIONS, TARGET_CHARACTER_ID,
    BC_MIN_ELO, DATA_DIR, AGENT_PORT
)
from src.env.observation_space import ObservationExtractor, IDLE_ACTION_STATES
from src.env.action_space import ActionMapper

logger = logging.getLogger(__name__)


class ReplayParser:
    """
    Parse un fichier .slp et retourne une séquence de (obs, action).
    Filtre les frames idle et s'assure que l'obs est alignée avec l'action suivante.
    """

    def __init__(self, expert_character_id: int = TARGET_CHARACTER_ID,
                 history_len: int = HISTORY_LEN):
        self.char_id = expert_character_id
        self.history_len = history_len
        self.obs_extractor = ObservationExtractor()
        self.action_mapper = ActionMapper()

    def parse_file(self, slp_path: str) -> List[Tuple[np.ndarray, int]]:
        """
        Parse un fichier replay et retourne une liste de (stacked_obs, action).
        Returns [] si le replay est invalide ou n'implique pas le personnage cible.
        """
        if not MELEE_AVAILABLE:
            return self._generate_dummy_data()

        try:
            console = melee.Console(
                path=slp_path,
                is_dolphin=False,
                allow_old_version=True,
            )
            console.connect()
        except Exception as e:
            logger.warning(f"Impossible d'ouvrir {slp_path}: {e}")
            return []

        # Détecter le port du personnage cible
        expert_port = self._detect_expert_port(console)
        if expert_port is None:
            console.stop()
            return []

        dataset = []
        obs_buffer = deque(maxlen=self.history_len)
        gamestate = console.step()

        while gamestate is not None:
            # Sauter les frames hors-jeu
            if gamestate.menu_state != melee.Menu.IN_GAME:
                gamestate = console.step()
                continue

            # Extraire observation
            obs = self.obs_extractor.extract(gamestate)
            obs_buffer.append(obs)

            if len(obs_buffer) == self.history_len:
                # Extraire l'action effectuée sur cette frame
                action = self._extract_action(gamestate, expert_port)

                # Filtrer les frames non-informationnelles
                if action is not None and self.obs_extractor.is_interesting_frame(
                    gamestate, expert_port
                ):
                    stacked = np.stack(list(obs_buffer), axis=0).astype(np.float32)
                    dataset.append((stacked, action))

            try:
                gamestate = console.step()
            except Exception:
                break

        console.stop()
        return dataset

    def _detect_expert_port(self, console) -> Optional[int]:
        """Trouve le port du joueur utilisant le personnage cible."""
        if not MELEE_AVAILABLE:
            return AGENT_PORT

        for _ in range(200):
            gs = console.step()
            if gs is None:
                break
            if gs.menu_state == melee.Menu.IN_GAME:
                for port, player in gs.players.items():
                    char_val = player.character.value if hasattr(player.character, 'value') else -1
                    if char_val == self.char_id:
                        return port
        return None

    def _extract_action(self, gamestate, port: int) -> Optional[int]:
        """Extrait l'action discrète depuis l'état de la manette."""
        if not hasattr(gamestate, 'players') or port not in gamestate.players:
            return None
        p = gamestate.players[port]
        cs = p.controller_state

        stick = (cs.main_stick.x, cs.main_stick.y)
        cstick = (cs.c_stick.x, cs.c_stick.y)
        buttons = {
            'a': cs.button[melee.Button.BUTTON_A] if MELEE_AVAILABLE else False,
            'b': cs.button[melee.Button.BUTTON_B] if MELEE_AVAILABLE else False,
            'x': cs.button[melee.Button.BUTTON_X] if MELEE_AVAILABLE else False,
            'y': cs.button[melee.Button.BUTTON_Y] if MELEE_AVAILABLE else False,
            'z': cs.button[melee.Button.BUTTON_Z] if MELEE_AVAILABLE else False,
            'l': cs.button[melee.Button.BUTTON_L] if MELEE_AVAILABLE else False,
            'r': cs.button[melee.Button.BUTTON_R] if MELEE_AVAILABLE else False,
        }

        return self.action_mapper.controller_to_action(stick, cstick, buttons)

    def _generate_dummy_data(self, n: int = 100) -> List[Tuple[np.ndarray, int]]:
        """Génère des données synthétiques pour tester sans replays."""
        data = []
        for _ in range(n):
            obs = np.random.randn(HISTORY_LEN, OBS_DIM).astype(np.float32) * 0.1
            action = np.random.randint(0, N_ACTIONS)
            data.append((obs, action))
        return data


class DatasetBuilder:
    """
    Construit le dataset d'entraînement depuis un dossier de replays .slp.
    Sauvegarde en format HDF5 pour un chargement rapide.
    """

    def __init__(self, raw_dir: Path = DATA_DIR / "raw",
                 processed_dir: Path = DATA_DIR / "processed"):
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.parser = ReplayParser()

    def build(self, output_name: str = "bc_dataset.h5",
              max_replays: Optional[int] = None) -> str:
        """
        Parse tous les .slp et sauvegarde en HDF5.
        Returns: chemin vers le fichier HDF5.
        """
        slp_files = list(self.raw_dir.glob("**/*.slp"))
        if max_replays:
            slp_files = slp_files[:max_replays]

        if not slp_files:
            logger.warning(f"Aucun fichier .slp trouvé dans {self.raw_dir}")
            logger.info("Génération de données synthétiques pour le test...")
            return self._build_dummy(output_name)

        output_path = str(self.processed_dir / output_name)
        logger.info(f"Parsing {len(slp_files)} replays...")

        all_obs, all_actions = [], []

        for slp_file in tqdm(slp_files, desc="Parsing replays"):
            data = self.parser.parse_file(str(slp_file))
            for obs, action in data:
                all_obs.append(obs)
                all_actions.append(action)

        if not all_obs:
            logger.warning("Aucune donnée extraite.")
            return self._build_dummy(output_name)

        obs_arr = np.array(all_obs, dtype=np.float32)
        act_arr = np.array(all_actions, dtype=np.int64)

        # Shuffle
        perm = np.random.permutation(len(obs_arr))
        obs_arr = obs_arr[perm]
        act_arr = act_arr[perm]

        # Sauvegarder en HDF5
        with h5py.File(output_path, 'w') as f:
            f.create_dataset('observations', data=obs_arr, compression='gzip')
            f.create_dataset('actions', data=act_arr, compression='gzip')
            f.attrs['n_samples'] = len(obs_arr)
            f.attrs['obs_shape'] = list(obs_arr.shape[1:])
            f.attrs['n_actions'] = N_ACTIONS

        logger.info(f"Dataset sauvegardé: {output_path} ({len(obs_arr)} samples)")
        return output_path

    def _build_dummy(self, output_name: str) -> str:
        """Dataset synthétique pour développement/tests."""
        output_path = str(self.processed_dir / output_name)
        n_samples = 10_000
        obs_arr = np.random.randn(n_samples, HISTORY_LEN, OBS_DIM).astype(np.float32) * 0.1
        act_arr = np.random.randint(0, N_ACTIONS, size=n_samples).astype(np.int64)

        with h5py.File(output_path, 'w') as f:
            f.create_dataset('observations', data=obs_arr, compression='gzip')
            f.create_dataset('actions', data=act_arr, compression='gzip')
            f.attrs['n_samples'] = n_samples
            f.attrs['dummy'] = True

        logger.info(f"Dataset synthétique créé: {output_path} ({n_samples} samples)")
        return output_path


class BCDataset(torch.utils.data.Dataset if False else object):
    """
    Dataset PyTorch pour le Behavioral Cloning.
    Charge depuis HDF5 avec accès mémoire efficace.
    """

    def __init__(self, h5_path: str, split: str = "train",
                 val_split: float = 0.1):
        import torch.utils.data
        self._base = torch.utils.data.Dataset

        with h5py.File(h5_path, 'r') as f:
            n = f.attrs['n_samples']
            n_val = int(n * val_split)
            n_train = n - n_val

            if split == "train":
                self.obs = f['observations'][:n_train]
                self.actions = f['actions'][:n_train]
            else:
                self.obs = f['observations'][n_train:]
                self.actions = f['actions'][n_train:]

        self.obs = torch.tensor(self.obs, dtype=torch.float32)
        self.actions = torch.tensor(self.actions, dtype=torch.long)

    def __len__(self):
        return len(self.actions)

    def __getitem__(self, idx):
        return self.obs[idx], self.actions[idx]


# Rendre BCDataset hériter de Dataset PyTorch proprement
try:
    import torch
    import torch.utils.data

    class BCDataset(torch.utils.data.Dataset):
        """Dataset PyTorch pour le Behavioral Cloning (HDF5)."""

        def __init__(self, h5_path: str, split: str = "train",
                     val_split: float = 0.1):
            with h5py.File(h5_path, 'r') as f:
                n = int(f.attrs['n_samples'])
                n_val = int(n * val_split)
                n_train = n - n_val

                if split == "train":
                    obs_np = f['observations'][:n_train]
                    act_np = f['actions'][:n_train]
                else:
                    obs_np = f['observations'][n_train:]
                    act_np = f['actions'][n_train:]

            self.obs = torch.tensor(obs_np, dtype=torch.float32)
            self.actions = torch.tensor(act_np, dtype=torch.long)

        def __len__(self):
            return len(self.actions)

        def __getitem__(self, idx):
            return self.obs[idx], self.actions[idx]

except ImportError:
    pass

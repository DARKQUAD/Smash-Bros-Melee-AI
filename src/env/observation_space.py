"""
Espace d'Observation — Extraction de GameState Melee.
Convertit un objet GameState libmelee en vecteur numpy normalisé.
"""

import numpy as np
from typing import Optional, List
try:
    import melee
    MELEE_AVAILABLE = True
except ImportError:
    MELEE_AVAILABLE = False
    # Stubs pour développement sans Dolphin
    class melee:
        class GameState:
            pass

from config import (
    OBS_DIM, HISTORY_LEN, ACTION_STATE_DIM,
    AGENT_PORT, HUMAN_PORT
)

# =====================================================================
# CONSTANTES MELEE
# =====================================================================

# Limites physiques du stage (pour normalisation)
STAGE_BOUNDS = {
    "x_min": -224.0, "x_max": 224.0,
    "y_min": -140.0, "y_max": 200.0,
    "vx_max": 10.0,  "vy_max": 10.0,
}

# États d'action "idle" (frames non-informationnelles)
IDLE_ACTION_STATES = {0, 1, 2, 11, 12}  # WAIT, SQUAT_WAIT, etc.

# Nombre d'états d'action totaux dans SSBM
N_ACTION_STATES = 400

# Informations sur les stages (positions des plateformes)
STAGE_PLATFORMS = {
    "BATTLEFIELD": [
        (-57.6, 57.6, 27.2),    # plateforme gauche
        (57.6, -57.6, 27.2),    # plateforme droite (symétrie)
        (0.0, 0.0, 54.4),       # plateforme haute
    ],
    "FINAL_DESTINATION": [],     # pas de plateformes
    "YOSHIS_STORY": [
        (-59.9, 0.0, 23.45),
        (0.0, 59.9, 23.45),
    ],
    "POKEMON_STADIUM": [
        (-50.0, 0.0, 25.0),
        (0.0, 50.0, 25.0),
    ],
    "DREAM_LAND_64": [
        (-77.8, 0.0, 30.24),
        (0.0, 77.8, 30.24),
        (0.0, 0.0, 51.43),
    ],
}


class ObservationExtractor:
    """
    Extrait et normalise un vecteur d'observation depuis un GameState.

    Dimensions du vecteur final:
    - Agent (joueur IA) : ~60 dims
    - Adversaire : ~60 dims
    - Stage context : ~20 dims
    - Match context : ~10 dims
    - Padding à OBS_DIM total : 520 dims
    """

    def __init__(self, agent_port: int = AGENT_PORT,
                 opp_port: int = HUMAN_PORT):
        self.agent_port = agent_port
        self.opp_port = opp_port

    def extract(self, gamestate) -> np.ndarray:
        """
        Extrait l'observation complète depuis un GameState.
        Returns: np.ndarray de forme (OBS_DIM,) — float32 normalisé
        """
        obs_parts = []

        # Extraction des données joueurs
        agent_vec = self._extract_player(gamestate, self.agent_port)
        opp_vec = self._extract_player(gamestate, self.opp_port)
        stage_vec = self._extract_stage(gamestate)
        match_vec = self._extract_match_context(gamestate)

        obs_parts.extend([agent_vec, opp_vec, stage_vec, match_vec])
        obs = np.concatenate(obs_parts, dtype=np.float32)

        # Padding ou troncature à OBS_DIM
        if len(obs) < OBS_DIM:
            obs = np.pad(obs, (0, OBS_DIM - len(obs)))
        elif len(obs) > OBS_DIM:
            obs = obs[:OBS_DIM]

        return obs

    def _extract_player(self, gamestate, port: int) -> np.ndarray:
        """Extrait les features d'un joueur (~60 dims)."""
        if not hasattr(gamestate, 'players') or port not in gamestate.players:
            return np.zeros(60, dtype=np.float32)

        p = gamestate.players[port]
        feats = []

        # Position normalisée
        feats.append(self._norm(p.position.x, STAGE_BOUNDS["x_min"], STAGE_BOUNDS["x_max"]))
        feats.append(self._norm(p.position.y, STAGE_BOUNDS["y_min"], STAGE_BOUNDS["y_max"]))

        # Vitesse normalisée
        feats.append(self._clip_norm(p.speed_x_self, -STAGE_BOUNDS["vx_max"], STAGE_BOUNDS["vx_max"]))
        feats.append(self._clip_norm(p.speed_y_self, -STAGE_BOUNDS["vy_max"], STAGE_BOUNDS["vy_max"]))
        feats.append(self._clip_norm(p.speed_ground_x_self, -STAGE_BOUNDS["vx_max"], STAGE_BOUNDS["vx_max"]))

        # Stocks (normalisé [0,1])
        feats.append(p.stock / 4.0)

        # Pourcentage de dégâts (normalisé — peut dépasser 100%)
        feats.append(min(p.percent / 200.0, 1.0))

        # Direction (facing)
        feats.append(1.0 if p.facing else -1.0)

        # Sauts restants
        feats.append(p.jumps_left / 2.0)

        # Force du bouclier
        feats.append(getattr(p, 'shield_strength', 60.0) / 60.0)

        # États booléens
        feats.append(float(p.on_ground))
        feats.append(float(getattr(p, 'invulnerable', False)))
        feats.append(float(getattr(p, 'nana', None) is not None))  # Ice Climbers

        # Frames de hitstun / hitlag
        feats.append(min(getattr(p, 'hitstun_frames_left', 0) / 30.0, 1.0))
        feats.append(min(getattr(p, 'hitlag_left', 0) / 10.0, 1.0))

        # Frame actuelle dans l'animation
        feats.append(min(p.action_frame / 60.0, 1.0))

        # Action state encodé en one-hot (400 dims — réduit à 20 par PCA-like bucket)
        action_bucket = self._bucket_action_state(p.action.value if hasattr(p.action, 'value') else 0)
        feats.extend(action_bucket)  # 20 dims

        # Distance aux bords du stage
        feats.append(self._norm(p.position.x, STAGE_BOUNDS["x_min"], STAGE_BOUNDS["x_max"]))

        # Padding à 60
        feats_arr = np.array(feats, dtype=np.float32)
        if len(feats_arr) < 60:
            feats_arr = np.pad(feats_arr, (0, 60 - len(feats_arr)))
        return feats_arr[:60]

    def _extract_stage(self, gamestate) -> np.ndarray:
        """Extrait les informations du stage (~20 dims)."""
        feats = []

        # Stage ID (one-hot sur 5 stages)
        stage_id = getattr(getattr(gamestate, 'stage', None), 'value', 0)
        stage_onehot = np.zeros(5)
        stage_onehot[min(stage_id % 5, 4)] = 1.0
        feats.extend(stage_onehot.tolist())

        # Distance entre les joueurs (normalisée)
        if hasattr(gamestate, 'players'):
            ports = list(gamestate.players.keys())
            if len(ports) >= 2:
                p1 = gamestate.players[ports[0]]
                p2 = gamestate.players[ports[1]]
                dx = (p2.position.x - p1.position.x) / 448.0  # normalisé [-1, 1]
                dy = (p2.position.y - p1.position.y) / 340.0
                feats.extend([dx, dy])
            else:
                feats.extend([0.0, 0.0])
        else:
            feats.extend([0.0, 0.0])

        # Padding à 20
        feats_arr = np.array(feats, dtype=np.float32)
        if len(feats_arr) < 20:
            feats_arr = np.pad(feats_arr, (0, 20 - len(feats_arr)))
        return feats_arr[:20]

    def _extract_match_context(self, gamestate) -> np.ndarray:
        """Extrait le contexte de match (~10 dims)."""
        feats = []

        # Timer normalisé
        frame = getattr(gamestate, 'frame', 0)
        feats.append(min(frame / (8 * 60 * 60), 1.0))  # 8 minutes max

        # Différence de stocks (perspective agent)
        if hasattr(gamestate, 'players'):
            agent_stocks = gamestate.players.get(self.agent_port)
            opp_stocks = gamestate.players.get(self.opp_port)
            if agent_stocks and opp_stocks:
                stock_diff = (agent_stocks.stock - opp_stocks.stock) / 4.0
                feats.append(stock_diff)
                pct_diff = (opp_stocks.percent - agent_stocks.percent) / 200.0
                feats.append(np.clip(pct_diff, -1.0, 1.0))
            else:
                feats.extend([0.0, 0.0])
        else:
            feats.extend([0.0, 0.0])

        # Padding à 10
        feats_arr = np.array(feats, dtype=np.float32)
        if len(feats_arr) < 10:
            feats_arr = np.pad(feats_arr, (0, 10 - len(feats_arr)))
        return feats_arr[:10]

    def _norm(self, value: float, lo: float, hi: float) -> float:
        """Normalise une valeur dans [0, 1]."""
        return (value - lo) / (hi - lo + 1e-8)

    def _clip_norm(self, value: float, lo: float, hi: float) -> float:
        """Normalise et clip dans [-1, 1]."""
        return float(np.clip((value - lo) / (hi - lo + 1e-8) * 2 - 1, -1.0, 1.0))

    def _bucket_action_state(self, action_id: int, n_buckets: int = 20) -> List[float]:
        """
        Réduit les ~400 action states en 20 buckets thématiques.
        Évite l'explosion dimensionnelle tout en gardant l'info sémantique.
        """
        buckets = np.zeros(n_buckets, dtype=np.float32)

        # Mapping grossier des action states SSBM
        ACTION_BUCKETS = {
            # Bucket 0: Marche/Course
            range(20, 26): 0,
            # Bucket 1: Saut
            range(26, 32): 1,
            # Bucket 2: Attaques normales au sol
            range(44, 64): 2,
            # Bucket 3: Aerials
            range(64, 80): 3,
            # Bucket 4: Spéciaux
            range(341, 371): 4,
            # Bucket 5: Grab/Throw
            range(212, 230): 5,
            # Bucket 6: Shield
            range(178, 200): 6,
            # Bucket 7: Dodge/Roll
            range(200, 215): 7,
            # Bucket 8: Hitstun
            range(75, 96): 8,
            # Bucket 9: Getup/Tech
            range(60, 75): 9,
            # Bucket 10: Ledge
            range(252, 260): 10,
        }

        for action_range, bucket_idx in ACTION_BUCKETS.items():
            if action_id in action_range:
                buckets[bucket_idx] = 1.0
                return buckets.tolist()

        # Bucket 19: Autre
        buckets[n_buckets - 1] = 1.0
        return buckets.tolist()

    def is_interesting_frame(self, gamestate, port: int) -> bool:
        """Retourne True si la frame contient une décision active (pour BC)."""
        if not hasattr(gamestate, 'players') or port not in gamestate.players:
            return False
        p = gamestate.players[port]
        action_val = p.action.value if hasattr(p.action, 'value') else 0
        return action_val not in IDLE_ACTION_STATES


class StackedObservation:
    """
    Maintient un buffer circulaire de HISTORY_LEN frames.
    Retourne un tenseur (HISTORY_LEN, OBS_DIM) pour le LSTM.
    """

    def __init__(self, history_len: int = HISTORY_LEN,
                 obs_dim: int = OBS_DIM):
        self.history_len = history_len
        self.obs_dim = obs_dim
        self.buffer: List[np.ndarray] = []
        self.extractor = ObservationExtractor()

    def reset(self):
        self.buffer = []

    def push(self, gamestate) -> Optional[np.ndarray]:
        """
        Ajoute une frame et retourne le tenseur empilé si le buffer est plein.
        Returns: np.ndarray (HISTORY_LEN, OBS_DIM) ou None si pas encore plein.
        """
        obs = self.extractor.extract(gamestate)
        self.buffer.append(obs)

        if len(self.buffer) > self.history_len:
            self.buffer.pop(0)

        if len(self.buffer) == self.history_len:
            return np.stack(self.buffer, axis=0).astype(np.float32)
        return None

    def get_current(self) -> np.ndarray:
        """Retourne le tenseur actuel (avec padding zéro si pas plein)."""
        if len(self.buffer) == 0:
            return np.zeros((self.history_len, self.obs_dim), dtype=np.float32)

        padded = [np.zeros(self.obs_dim, dtype=np.float32)] * (
            self.history_len - len(self.buffer)
        ) + self.buffer
        return np.stack(padded, axis=0).astype(np.float32)

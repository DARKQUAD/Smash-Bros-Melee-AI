"""
SSBM AI — Configuration Centralisée
Modifiez ce fichier pour adapter le projet à votre setup.
"""

import os
from dataclasses import dataclass, field
from typing import List, Dict, Tuple
from pathlib import Path

# =====================================================================
# CHEMINS SYSTÈME
# =====================================================================
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
LOGS_DIR = BASE_DIR / "logs"
DB_PATH = BASE_DIR / "profiles.db"
ELO_POOL_DIR = CHECKPOINTS_DIR / "elo_pool"

# Créer les répertoires si absents
for d in [DATA_DIR, CHECKPOINTS_DIR, LOGS_DIR, ELO_POOL_DIR,
          DATA_DIR / "raw", DATA_DIR / "processed"]:
    d.mkdir(parents=True, exist_ok=True)

# =====================================================================
# DOLPHIN / SLIPPI
# =====================================================================
DOLPHIN_PATH = os.getenv("DOLPHIN_PATH", "C:/Users/Utilisateur/AppData/Roaming/Slippi Launcher/netplay/Slippi Dolphin.exe")
ISO_PATH     = os.getenv("ISO_PATH",     "C:/Melee/SSBM.iso")
SLIPPI_PORT  = int(os.getenv("SLIPPI_PORT", "51441"))
DOLPHIN_HEADLESS = os.getenv("DOLPHIN_HEADLESS", "true").lower() == "true"

# =====================================================================
# PERSONNAGE CIBLE
# =====================================================================
# Options: "FOX", "FALCO", "MARTH", "SHEIK", "JIGGLYPUFF", "CFALCON"
TARGET_CHARACTER = os.getenv("TARGET_CHARACTER", "FOX")
TARGET_CHARACTER_ID = {
    "FOX": 2, "FALCO": 20, "MARTH": 4, "SHEIK": 7,
    "JIGGLYPUFF": 15, "CFALCON": 0,
}.get(TARGET_CHARACTER, 2)

# Stage par défaut pour l'entraînement
TRAINING_STAGE = "BATTLEFIELD"  # le plus neutre

# =====================================================================
# ESPACE D'OBSERVATION
# =====================================================================
OBS_DIM = 520           # dimension par frame
HISTORY_LEN = 8         # frames d'historique
ACTION_STATE_DIM = 400  # one-hot pour les ~400 action states de SSBM

# =====================================================================
# ESPACE D'ACTION
# =====================================================================
N_STICK_DIRS = 19       # directions discrètes du stick analogique
N_CSTICK_DIRS = 5       # directions du C-stick
N_BUTTONS = 6           # boutons digitaux
N_MACROS = 20           # actions composées (wavedash, L-cancel, etc.)
N_ACTIONS = N_STICK_DIRS + N_CSTICK_DIRS + N_BUTTONS + N_MACROS  # ≈ 50

# =====================================================================
# RÉSEAU DE NEURONES
# =====================================================================
SPATIAL_DIM = 256       # dim après encodeur spatial
LSTM_HIDDEN = 512       # hidden size LSTM
LSTM_LAYERS = 2
OPP_EMBED_DIM = 128     # dimension profil adversaire

# =====================================================================
# PHASE 1 — BEHAVIORAL CLONING
# =====================================================================
BC_EPOCHS = 100
BC_BATCH_SIZE = 256
BC_LR = 3e-4
BC_WEIGHT_DECAY = 1e-5
BC_VAL_SPLIT = 0.1
BC_MIN_ELO = 1400       # ELO Slippi minimum pour les replays

# GAIL
GAIL_EPOCHS = 20
GAIL_DISC_LR = 1e-4

# =====================================================================
# PHASE 2 — PPO
# =====================================================================
PPO_LR = 3e-4
PPO_GAMMA = 0.99
PPO_GAE_LAMBDA = 0.95
PPO_CLIP_EPS = 0.2
PPO_ENTROPY_COEF = 0.02
PPO_VALUE_COEF = 0.5
PPO_MAX_GRAD_NORM = 0.5
PPO_N_STEPS = 2048
PPO_N_EPOCHS = 10
PPO_BATCH_SIZE = 256
PPO_N_ENVS = 8          # instances Dolphin parallèles (adapter selon RAM)
PPO_TOTAL_TIMESTEPS = 20_000_000

# =====================================================================
# PHASE 2 — ELO / SELF-PLAY
# =====================================================================
ELO_INITIAL = 1000
ELO_K_FACTOR = 32
ELO_CHECKPOINT_EVERY = 100   # parties entre checkpoints
ELO_MAX_POOL_SIZE = 20       # nombre max de checkpoints dans le pool
PFSP_TEMPERATURE = 200.0     # douceur de la sélection PFSP

# =====================================================================
# PHASE 3 — META-LEARNING (MAML)
# =====================================================================
MAML_INNER_LR = 1e-3
MAML_OUTER_LR = 1e-4
MAML_INNER_STEPS = 5
MAML_TASKS_PER_BATCH = 16
MAML_META_EPOCHS = 500

# =====================================================================
# RÉCOMPENSES (Phase 2)
# =====================================================================
REWARD_WEIGHTS: Dict[str, float] = {
    "stock_diff":          10.0,
    "stock_lost":         -10.0,
    "damage_dealt":         0.03,
    "damage_taken":        -0.04,
    "stage_control":        0.01,
    "approach_success":     0.5,
    "whiff_punish":         1.0,
    "l_cancel_success":     0.2,
    "l_cancel_missed":     -0.3,
    "edgeguard_success":    2.0,
    "tech_chase_hit":       0.8,
    "combo_extension":      0.4,
    "offstage_danger":     -0.05,
    "survival_bonus":       0.01,
    "stalling_penalty":    -0.5,
    "repetition_penalty":  -0.3,
    "camping_penalty":     -0.2,
}

# =====================================================================
# PROFIL ADVERSAIRE
# =====================================================================
PROFILE_UPDATE_WINDOW = 60     # frames pour une fenêtre d'analyse
PROFILE_HISTORY_LEN = 300      # frames pour détection stalling
ACTION_REPEAT_WINDOW = 8       # frames pour détection répétition

# =====================================================================
# CURRICULUM D'ENTRAÎNEMENT
# =====================================================================
CURRICULUM_LEVELS = [
    {"name": "BC Baseline",       "min_elo": 0,    "win_threshold": 0.60},
    {"name": "Self-Play Basique", "min_elo": 1200, "win_threshold": 0.65},
    {"name": "Self-Play Avancé",  "min_elo": 1500, "win_threshold": 0.70},
    {"name": "VS Humain Débutant","min_elo": 0,    "win_threshold": 0.75},
    {"name": "VS Humain Inter.",  "min_elo": 0,    "win_threshold": 0.60},
    {"name": "VS Humain Expert",  "min_elo": 0,    "win_threshold": 0.50},
]

# =====================================================================
# PORTS MANETTE
# =====================================================================
AGENT_PORT = 1      # port Dolphin de l'agent IA (joueur 1)
HUMAN_PORT = 2      # port Dolphin du joueur humain (joueur 2)
AGENT2_PORT = 3     # second agent IA (MODE 2 uniquement)

# =====================================================================
# DASHBOARD
# =====================================================================
DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = 5000
DASHBOARD_DEBUG = False

# =====================================================================
# LOGGING
# =====================================================================
LOG_LEVEL = "INFO"
TENSORBOARD_DIR = LOGS_DIR / "tensorboard"
WANDB_PROJECT = "ssbm-ai"
WANDB_ENTITY = None   # votre entité WandB (optionnel)

# =====================================================================
# VERSION MODÈLE
# =====================================================================
MODEL_VERSION = "1.0.0"

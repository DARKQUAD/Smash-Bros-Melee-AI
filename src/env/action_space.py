"""
Espace d'Action Discret pour Super Smash Bros. Melee.
Convertit des actions discrètes en inputs manette pour Dolphin/libmelee.
"""

import numpy as np
from enum import IntEnum
from typing import Tuple, NamedTuple
try:
    import melee
    MELEE_AVAILABLE = True
except ImportError:
    MELEE_AVAILABLE = False

from config import (
    N_STICK_DIRS, N_CSTICK_DIRS, N_BUTTONS, N_MACROS, N_ACTIONS
)

# =====================================================================
# DÉFINITION DES ACTIONS
# =====================================================================

class StickDir(IntEnum):
    NEUTRAL = 0
    UP = 1; DOWN = 2; LEFT = 3; RIGHT = 4
    UP_LEFT = 5; UP_RIGHT = 6; DOWN_LEFT = 7; DOWN_RIGHT = 8
    HARD_LEFT = 9; HARD_RIGHT = 10; HARD_UP = 11; HARD_DOWN = 12
    HARD_UP_LEFT = 13; HARD_UP_RIGHT = 14
    HARD_DOWN_LEFT = 15; HARD_DOWN_RIGHT = 16
    SLIGHT_DOWN_LEFT = 17; SLIGHT_DOWN_RIGHT = 18  # pour wavedash

class CStickDir(IntEnum):
    NEUTRAL = 0; UP = 1; DOWN = 2; LEFT = 3; RIGHT = 4

class ButtonAction(IntEnum):
    A = 0; B = 1; JUMP = 2; Z = 3; L = 4; R = 5

class MacroAction(IntEnum):
    WAVEDASH_LEFT = 0; WAVEDASH_RIGHT = 1
    L_CANCEL = 2
    TECH_IN_PLACE = 3; TECH_LEFT = 4; TECH_RIGHT = 5
    ROLL_LEFT = 6; ROLL_RIGHT = 7
    SHINE = 8         # Fox/Falco B-down
    NAIR = 9; BAIR = 10; UAIR = 11; DAIR = 12; FAIR = 13
    SHORT_HOP = 14; FULL_HOP = 15
    DASH_DANCE_LEFT = 16; DASH_DANCE_RIGHT = 17
    GRAB = 18
    SPOT_DODGE = 19

# Offsets dans l'espace d'action total
STICK_OFFSET = 0
CSTICK_OFFSET = N_STICK_DIRS
BUTTON_OFFSET = N_STICK_DIRS + N_CSTICK_DIRS
MACRO_OFFSET = N_STICK_DIRS + N_CSTICK_DIRS + N_BUTTONS

# =====================================================================
# VALEURS ANALOGIQUES PAR DIRECTION
# =====================================================================

# (x, y) normalisé dans [-1.0, 1.0]
STICK_VALUES: dict = {
    StickDir.NEUTRAL:          (0.0,   0.0),
    StickDir.UP:               (0.0,   1.0),
    StickDir.DOWN:             (0.0,  -1.0),
    StickDir.LEFT:            (-1.0,   0.0),
    StickDir.RIGHT:            (1.0,   0.0),
    StickDir.UP_LEFT:         (-0.7,   0.7),
    StickDir.UP_RIGHT:         (0.7,   0.7),
    StickDir.DOWN_LEFT:       (-0.7,  -0.7),
    StickDir.DOWN_RIGHT:       (0.7,  -0.7),
    StickDir.HARD_LEFT:       (-1.0,   0.0),
    StickDir.HARD_RIGHT:       (1.0,   0.0),
    StickDir.HARD_UP:          (0.0,   1.0),
    StickDir.HARD_DOWN:        (0.0,  -1.0),
    StickDir.HARD_UP_LEFT:    (-1.0,   1.0),
    StickDir.HARD_UP_RIGHT:    (1.0,   1.0),
    StickDir.HARD_DOWN_LEFT:  (-1.0,  -1.0),
    StickDir.HARD_DOWN_RIGHT:  (1.0,  -1.0),
    StickDir.SLIGHT_DOWN_LEFT: (-0.95, -0.30),  # angle wavedash
    StickDir.SLIGHT_DOWN_RIGHT:(0.95, -0.30),
}

CSTICK_VALUES: dict = {
    CStickDir.NEUTRAL: (0.5, 0.5),
    CStickDir.UP:      (0.5, 1.0),
    CStickDir.DOWN:    (0.5, 0.0),
    CStickDir.LEFT:    (0.0, 0.5),
    CStickDir.RIGHT:   (1.0, 0.5),
}

# =====================================================================
# CLASSE PRINCIPALE
# =====================================================================

class ControllerState(NamedTuple):
    """État complet d'une manette GC."""
    main_stick: Tuple[float, float] = (0.0, 0.0)
    c_stick:    Tuple[float, float] = (0.5, 0.5)
    a: bool = False
    b: bool = False
    x: bool = False   # saut
    z: bool = False
    l: bool = False
    r: bool = False
    l_shoulder: float = 0.0
    r_shoulder: float = 0.0

    def to_neutral(self) -> 'ControllerState':
        return ControllerState()


class ActionMapper:
    """
    Mappe entre actions discrètes (int) et états de manette (ControllerState).

    Les macros (wavedash, L-cancel, etc.) sont séquencées sur plusieurs frames.
    Le gestionnaire de séquence dans MeleeEnv gère leur exécution.
    """

    @staticmethod
    def action_to_controller(action_id: int) -> Tuple[ControllerState, int]:
        """
        Convertit un action_id en ControllerState.
        Returns: (ControllerState, n_frames_to_hold)
        """
        # --- Stick principal ---
        if action_id < CSTICK_OFFSET:
            stick_dir = StickDir(action_id)
            sx, sy = STICK_VALUES[stick_dir]
            return ControllerState(main_stick=(sx, sy)), 1

        # --- C-stick ---
        if action_id < BUTTON_OFFSET:
            cstick_dir = CStickDir(action_id - CSTICK_OFFSET)
            cx, cy = CSTICK_VALUES[cstick_dir]
            return ControllerState(c_stick=(cx, cy)), 1

        # --- Boutons ---
        if action_id < MACRO_OFFSET:
            btn = ButtonAction(action_id - BUTTON_OFFSET)
            return ActionMapper._button_to_controller(btn), 1

        # --- Macros ---
        macro = MacroAction(action_id - MACRO_OFFSET)
        return ActionMapper._macro_to_controller(macro)

    @staticmethod
    def _button_to_controller(btn: ButtonAction) -> ControllerState:
        if btn == ButtonAction.A:    return ControllerState(a=True)
        if btn == ButtonAction.B:    return ControllerState(b=True)
        if btn == ButtonAction.JUMP: return ControllerState(x=True)
        if btn == ButtonAction.Z:    return ControllerState(z=True)
        if btn == ButtonAction.L:    return ControllerState(l=True, l_shoulder=1.0)
        if btn == ButtonAction.R:    return ControllerState(r=True, r_shoulder=1.0)
        return ControllerState()

    @staticmethod
    def _macro_to_controller(macro: MacroAction) -> Tuple[ControllerState, int]:
        """Retourne l'état INITIAL de la macro (frame 0)."""
        if macro == MacroAction.WAVEDASH_LEFT:
            # Frame 1: sauter, Frame 4: L + stick bas-gauche
            return ControllerState(x=True), 1
        if macro == MacroAction.WAVEDASH_RIGHT:
            return ControllerState(x=True), 1
        if macro == MacroAction.L_CANCEL:
            return ControllerState(l=True, l_shoulder=1.0), 1
        if macro == MacroAction.SHINE:
            return ControllerState(main_stick=(0.0, -1.0), b=True), 1
        if macro == MacroAction.SHORT_HOP:
            return ControllerState(x=True), 2  # relâcher après 2 frames
        if macro == MacroAction.FULL_HOP:
            return ControllerState(x=True), 5
        if macro == MacroAction.GRAB:
            return ControllerState(z=True), 1
        if macro == MacroAction.SPOT_DODGE:
            return ControllerState(main_stick=(0.0, -1.0), l=True), 1
        if macro == MacroAction.ROLL_LEFT:
            return ControllerState(main_stick=(-1.0, 0.0), l=True), 1
        if macro == MacroAction.ROLL_RIGHT:
            return ControllerState(main_stick=(1.0, 0.0), l=True), 1
        if macro == MacroAction.NAIR:
            return ControllerState(x=True, a=True), 1
        if macro == MacroAction.FAIR:
            return ControllerState(x=True, main_stick=(1.0, 0.0), a=True), 1
        if macro == MacroAction.BAIR:
            return ControllerState(x=True, main_stick=(-1.0, 0.0), a=True), 1
        if macro == MacroAction.UAIR:
            return ControllerState(x=True, main_stick=(0.0, 1.0), a=True), 1
        if macro == MacroAction.DAIR:
            return ControllerState(x=True, main_stick=(0.0, -1.0), a=True), 1
        if macro in (MacroAction.TECH_IN_PLACE, MacroAction.TECH_LEFT, MacroAction.TECH_RIGHT):
            return ControllerState(r=True), 1
        if macro == MacroAction.DASH_DANCE_LEFT:
            return ControllerState(main_stick=(-1.0, 0.0)), 3
        if macro == MacroAction.DASH_DANCE_RIGHT:
            return ControllerState(main_stick=(1.0, 0.0)), 3
        return ControllerState(), 1

    @staticmethod
    def controller_to_action(stick: Tuple[float, float],
                              cstick: Tuple[float, float],
                              buttons: dict) -> int:
        """
        Mappe un état de manette vers l'action discrète la plus proche.
        Utilisé pour annoter les replays humains.
        """
        sx, sy = stick

        # Déterminer la direction du stick la plus proche
        best_dir = StickDir.NEUTRAL
        best_dist = float('inf')

        for stick_dir, (vx, vy) in STICK_VALUES.items():
            dist = (sx - vx)**2 + (sy - vy)**2
            if dist < best_dist:
                best_dist = dist
                best_dir = stick_dir

        # Vérifier si un bouton est pressé
        if buttons.get('a', False): return BUTTON_OFFSET + ButtonAction.A
        if buttons.get('b', False): return BUTTON_OFFSET + ButtonAction.B
        if buttons.get('x', False) or buttons.get('y', False):
            return BUTTON_OFFSET + ButtonAction.JUMP
        if buttons.get('z', False): return BUTTON_OFFSET + ButtonAction.Z
        if buttons.get('l', False): return BUTTON_OFFSET + ButtonAction.L
        if buttons.get('r', False): return BUTTON_OFFSET + ButtonAction.R

        # Vérifier C-stick
        cx, cy = cstick
        if abs(cx - 0.5) > 0.3 or abs(cy - 0.5) > 0.3:
            if cy > 0.7:   return CSTICK_OFFSET + CStickDir.UP
            if cy < 0.3:   return CSTICK_OFFSET + CStickDir.DOWN
            if cx < 0.2:   return CSTICK_OFFSET + CStickDir.LEFT
            if cx > 0.8:   return CSTICK_OFFSET + CStickDir.RIGHT

        return int(best_dir)

    @staticmethod
    def get_action_name(action_id: int) -> str:
        """Retourne le nom lisible d'une action."""
        if action_id < CSTICK_OFFSET:
            return f"STICK_{StickDir(action_id).name}"
        if action_id < BUTTON_OFFSET:
            return f"CSTICK_{CStickDir(action_id - CSTICK_OFFSET).name}"
        if action_id < MACRO_OFFSET:
            return f"BTN_{ButtonAction(action_id - BUTTON_OFFSET).name}"
        return f"MACRO_{MacroAction(action_id - MACRO_OFFSET).name}"


class MacroSequencer:
    """
    Gère l'exécution multi-frames des macros techniques.
    Wavedash = saut (frame 1) → attendre → L + stick diagonal (frame 4).
    """

    def __init__(self):
        self.sequence: list = []
        self.seq_index: int = 0

    def start_macro(self, macro: MacroAction, facing_right: bool = True):
        """Initialise la séquence de frames pour une macro."""
        self.seq_index = 0
        self.sequence = self._build_sequence(macro, facing_right)

    def _build_sequence(self, macro: MacroAction,
                        facing_right: bool) -> list:
        """Retourne la liste de ControllerState par frame."""
        neutral = ControllerState()
        sign = 1.0 if facing_right else -1.0

        if macro == MacroAction.WAVEDASH_LEFT:
            return [
                ControllerState(x=True),           # f1: sauter
                neutral, neutral,                   # f2-3: attendre (min jump)
                ControllerState(                    # f4: L + stick
                    main_stick=(-0.95, -0.30),
                    l=True, l_shoulder=1.0
                ),
                neutral,                            # f5: relâcher
            ]
        if macro == MacroAction.WAVEDASH_RIGHT:
            return [
                ControllerState(x=True),
                neutral, neutral,
                ControllerState(main_stick=(0.95, -0.30), l=True, l_shoulder=1.0),
                neutral,
            ]
        if macro == MacroAction.SHORT_HOP:
            return [ControllerState(x=True), neutral]  # relâcher immédiatement
        if macro == MacroAction.SHINE:
            return [
                ControllerState(main_stick=(0.0, -1.0), b=True),
                neutral,
            ]
        if macro == MacroAction.L_CANCEL:
            return [ControllerState(l=True, l_shoulder=1.0), neutral]

        # Défaut: un seul état
        state, _ = ActionMapper._macro_to_controller(macro)
        return [state, neutral]

    def step(self) -> Tuple[ControllerState, bool]:
        """
        Retourne l'état de la frame actuelle et True si la séquence est terminée.
        """
        if not self.sequence or self.seq_index >= len(self.sequence):
            return ControllerState(), True

        state = self.sequence[self.seq_index]
        self.seq_index += 1
        done = (self.seq_index >= len(self.sequence))
        return state, done

    def is_running(self) -> bool:
        return bool(self.sequence) and self.seq_index < len(self.sequence)

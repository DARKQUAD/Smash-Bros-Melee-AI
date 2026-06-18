"""
Pattern Detector — Détection automatique des habitudes de jeu en temps réel.
Utilisé en MODE 3 (observation) et MODE 1 (adaptation directe).
"""

import numpy as np
from collections import deque, Counter
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)

# =====================================================================
# CONSTANTES — Action States SSBM
# =====================================================================
# Approximations des action states libmelee (vérifier avec la version installée)
AS_ROLL_LEFT        = 233
AS_ROLL_RIGHT       = 234
AS_SPOTDODGE        = 235
AS_AIR_DODGE        = 236
AS_SHIELD           = {178, 179, 180}
AS_TECH_IN_PLACE    = {199, 200}
AS_TECH_LEFT        = {201, 202}
AS_TECH_RIGHT       = {203, 204}
AS_AERIAL_RANGE     = range(64, 80)     # aerials génériques
AS_LANDING_RANGE    = range(291, 296)   # landing lag
AS_GRAB_RANGE       = range(210, 220)
AS_LEDGE_RANGE      = range(252, 264)   # sur le bord
AS_HITSTUN_RANGE    = range(75, 96)
AS_ATTACK_RANGE     = range(44, 64)     # attaques sol


@dataclass
class FrameAnalysis:
    """Résultat d'analyse d'une fenêtre de frames pour un joueur."""
    # Approches
    aerial_approach_rate:   float = 0.0
    dash_approach_rate:     float = 0.0
    projectile_camp_rate:   float = 0.0

    # Défense
    shield_frequency:       float = 0.0
    spotdodge_frequency:    float = 0.0
    roll_left_count:        int   = 0
    roll_right_count:       int   = 0
    di_direction_avg:       float = 0.0
    di_consistency:         float = 0.0

    # Technique
    l_cancel_attempts:      int   = 0
    l_cancel_successes:     int   = 0
    l_cancel_rate:          float = 0.0
    tech_attempts:          int   = 0
    tech_successes:         int   = 0
    tech_rate:              float = 0.0

    # Timing
    avg_reaction_frames:    float = 8.0
    combo_break_rate:       float = 0.0

    # Score de compétence global [0, 1]
    skill_score:            float = 0.0

    # Patterns spécifiques détectés
    ledge_options:          Dict[str, int] = field(default_factory=dict)
    punish_routes:          List[str]      = field(default_factory=list)


class PatternDetector:
    """
    Analyse une séquence de frames et extrait les patterns comportementaux.
    Conçu pour fonctionner en temps réel avec une fenêtre glissante.
    """

    def __init__(self, window_size: int = 60):  # 1 seconde @ 60fps
        self.window_size = window_size
        # Historiques glissants
        self._action_history:   deque = deque(maxlen=600)  # 10s
        self._position_history: deque = deque(maxlen=600)
        self._di_history:       deque = deque(maxlen=100)
        self._hit_events:       List[dict] = []

    def analyze(self, frames: List, port: int) -> FrameAnalysis:
        """
        Analyse une fenêtre de frames pour un joueur spécifique.

        Args:
            frames: liste de GameState libmelee
            port:   port du joueur à analyser
        Returns:
            FrameAnalysis avec toutes les métriques
        """
        if not frames:
            return FrameAnalysis()

        player_states = []
        for f in frames:
            if hasattr(f, 'players') and port in f.players:
                player_states.append(f.players[port])

        if not player_states:
            return FrameAnalysis()

        result = FrameAnalysis()
        n = len(player_states)

        # ----------------------------------------------------------------
        # 1. Actions count
        # ----------------------------------------------------------------
        action_vals = [
            getattr(s.action, 'value', 0) for s in player_states
        ]
        ac = Counter(action_vals)
        total = max(n, 1)

        result.shield_frequency   = sum(ac.get(a, 0) for a in AS_SHIELD) / total
        result.spotdodge_frequency = ac.get(AS_SPOTDODGE, 0) / total
        result.roll_left_count    = ac.get(AS_ROLL_LEFT, 0)
        result.roll_right_count   = ac.get(AS_ROLL_RIGHT, 0)

        # Approche aérienne
        aerial_count = sum(ac.get(a, 0) for a in AS_AERIAL_RANGE)
        result.aerial_approach_rate = aerial_count / total

        # ----------------------------------------------------------------
        # 2. L-cancel detection
        # ----------------------------------------------------------------
        lc_attempts, lc_success = self._count_l_cancels(player_states)
        result.l_cancel_attempts  = lc_attempts
        result.l_cancel_successes = lc_success
        result.l_cancel_rate = (lc_success / lc_attempts) if lc_attempts > 0 else 0.0

        # ----------------------------------------------------------------
        # 3. Tech detection
        # ----------------------------------------------------------------
        tech_att, tech_ok = self._count_techs(player_states)
        result.tech_attempts  = tech_att
        result.tech_successes = tech_ok
        result.tech_rate = (tech_ok / tech_att) if tech_att > 0 else 0.0

        # ----------------------------------------------------------------
        # 4. DI analysis
        # ----------------------------------------------------------------
        result.di_direction_avg, result.di_consistency = self._analyze_di(
            player_states
        )

        # ----------------------------------------------------------------
        # 5. Ledge options
        # ----------------------------------------------------------------
        result.ledge_options = self._count_ledge_options(player_states, action_vals)

        # ----------------------------------------------------------------
        # 6. Score global
        # ----------------------------------------------------------------
        result.skill_score = self._compute_skill_score(result)

        return result

    def _count_l_cancels(self, states: List) -> Tuple[int, int]:
        """
        Compte les L-cancels tentés et réussis.
        Un L-cancel réduit le landing lag de 50%.
        Détection : aerial → atterrissage avec landing lag court.
        """
        attempts, successes = 0, 0
        for i in range(1, len(states)):
            prev = states[i - 1]
            curr = states[i]
            prev_action = getattr(prev.action, 'value', 0)
            curr_action = getattr(curr.action, 'value', 0)

            # Atterrissage depuis une aerial
            was_aerial = prev_action in AS_AERIAL_RANGE
            just_landed = (not getattr(prev, 'on_ground', True) and
                          getattr(curr, 'on_ground', False))

            if was_aerial and just_landed:
                attempts += 1
                # Landing lag réduit = L-cancel réussi
                if curr_action not in range(291, 296):
                    successes += 1

        return attempts, successes

    def _count_techs(self, states: List) -> Tuple[int, int]:
        """Compte les tech opportunities et les techs réussis."""
        attempts, successes = 0, 0
        for i in range(1, len(states)):
            prev = states[i - 1]
            curr = states[i]
            prev_action = getattr(prev.action, 'value', 0)
            curr_action = getattr(curr.action, 'value', 0)

            # Hitstun → ground = tech opportunity
            was_in_hitstun = prev_action in AS_HITSTUN_RANGE
            hit_ground = (not getattr(prev, 'on_ground', True) and
                         getattr(curr, 'on_ground', False))

            if was_in_hitstun and hit_ground:
                attempts += 1
                # Tech réussi si dans tech states
                tech_states = set(AS_TECH_IN_PLACE) | set(AS_TECH_LEFT) | set(AS_TECH_RIGHT)
                if curr_action in tech_states:
                    successes += 1

        return attempts, successes

    def _analyze_di(self, states: List) -> Tuple[float, float]:
        """
        Analyse la direction de DI (Directional Influence).
        Retourne (direction_moyenne [-1,1], cohérence [0,1]).
        """
        di_samples = []
        for i in range(1, len(states)):
            prev = states[i - 1]
            curr = states[i]
            prev_action = getattr(prev.action, 'value', 0)

            # Frames en hitstun
            if prev_action in AS_HITSTUN_RANGE:
                # Stick X comme proxy de la direction DI
                cs = getattr(curr, 'controller_state', None)
                if cs:
                    stick_x = getattr(getattr(cs, 'main_stick', None), 'x', 0.0) or 0.0
                    di_samples.append(stick_x)

        if not di_samples:
            return 0.0, 0.0

        di_arr = np.array(di_samples)
        direction_avg = float(np.mean(di_arr))
        # Cohérence = 1 - (écart-type normalisé)
        consistency = max(0.0, 1.0 - float(np.std(di_arr)))

        return direction_avg, consistency

    def _count_ledge_options(self, states: List,
                              action_vals: List[int]) -> Dict[str, int]:
        """Compte les options depuis le ledge (bord de scène)."""
        options = Counter()
        for i in range(1, len(states)):
            prev_action = action_vals[i - 1]
            curr_action = action_vals[i]

            if prev_action in AS_LEDGE_RANGE:
                # Classer l'option suivante
                if curr_action in AS_AERIAL_RANGE:
                    options["ledge_jump_aerial"] += 1
                elif curr_action in AS_ATTACK_RANGE:
                    options["ledge_attack"] += 1
                elif curr_action == AS_ROLL_LEFT or curr_action == AS_ROLL_RIGHT:
                    options["ledge_roll"] += 1
                elif curr_action in AS_SHIELD:
                    options["ledge_getup_shield"] += 1
                else:
                    options["ledge_normal_getup"] += 1

        return dict(options)

    def _compute_skill_score(self, result: FrameAnalysis) -> float:
        """Score composite de niveau technique [0, 1]."""
        score = 0.0
        weights = {
            "l_cancel": (result.l_cancel_rate, 0.35),
            "tech":     (result.tech_rate, 0.30),
            "di_cons":  (result.di_consistency, 0.20),
            "no_roll":  (1.0 - min(result.roll_left_count +
                                    result.roll_right_count, 10) / 10.0, 0.15),
        }
        for name, (val, w) in weights.items():
            score += val * w
        return float(np.clip(score, 0.0, 1.0))


class RealtimePatternTracker:
    """
    Tracker de patterns en temps réel pour une session de jeu entière.
    Maintient une fenêtre glissante et met à jour le profil incrémentalement.
    """

    def __init__(self, port: int, window_size: int = 120):
        self.port = port
        self.window_size = window_size
        self.detector = PatternDetector(window_size)
        self._frame_buffer: deque = deque(maxlen=window_size)
        self._analyses: List[FrameAnalysis] = []
        self._update_every = 60  # analyser toutes les 60 frames

    def push_frame(self, gamestate) -> Optional[FrameAnalysis]:
        """
        Ajoute une frame. Retourne une analyse si fenêtre pleine.
        Appelé @ 60 FPS.
        """
        self._frame_buffer.append(gamestate)

        if (len(self._frame_buffer) == self.window_size and
                len(self._frame_buffer) % self._update_every == 0):
            analysis = self.detector.analyze(
                list(self._frame_buffer), self.port
            )
            self._analyses.append(analysis)
            return analysis
        return None

    def get_aggregated_stats(self) -> FrameAnalysis:
        """Retourne les stats agrégées sur toutes les analyses."""
        if not self._analyses:
            return FrameAnalysis()

        result = FrameAnalysis()
        n = len(self._analyses)

        result.aerial_approach_rate  = np.mean([a.aerial_approach_rate for a in self._analyses])
        result.shield_frequency      = np.mean([a.shield_frequency for a in self._analyses])
        result.spotdodge_frequency   = np.mean([a.spotdodge_frequency for a in self._analyses])
        result.l_cancel_rate         = np.mean([a.l_cancel_rate for a in self._analyses])
        result.tech_rate             = np.mean([a.tech_rate for a in self._analyses])
        result.di_direction_avg      = np.mean([a.di_direction_avg for a in self._analyses])
        result.di_consistency        = np.mean([a.di_consistency for a in self._analyses])
        result.skill_score           = np.mean([a.skill_score for a in self._analyses])

        # Agréger ledge options
        all_ledge: Counter = Counter()
        for a in self._analyses:
            all_ledge.update(a.ledge_options)
        result.ledge_options = dict(all_ledge)

        return result

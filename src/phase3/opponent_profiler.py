"""
Opponent Profiler — Construit et met à jour les profils adversariaux en temps réel.
Combine les données du MODE 1 (direct) et MODE 3 (observation).
"""

import numpy as np
import logging
from typing import Optional, List
from datetime import datetime

from config import OPP_EMBED_DIM, PROFILE_UPDATE_WINDOW
from src.database.models import AdversarialProfile, BehavioralStats
from src.database.player_profile_db import PlayerProfileDB
from src.phase3.pattern_detector import RealtimePatternTracker, FrameAnalysis

logger = logging.getLogger(__name__)


class OpponentProfiler:
    """
    Gère la construction et la mise à jour en temps réel du profil adversarial.

    Usage:
    - MODE 1: update_from_live_match() à chaque frame
    - MODE 3: update_from_observation() à chaque frame

    Le profil est persisté en base après chaque match.
    """

    def __init__(self, db: PlayerProfileDB,
                 window_size: int = PROFILE_UPDATE_WINDOW):
        self.db = db
        self.window_size = window_size
        self._active_profiles: dict = {}        # player_id → AdversarialProfile
        self._active_trackers: dict = {}        # player_id → RealtimePatternTracker
        self._session_analyses: dict = {}       # player_id → List[FrameAnalysis]

    # ===================================================================
    # API PUBLIQUE
    # ===================================================================

    def start_tracking(self, player_id: str, port: int,
                       display_name: str = "") -> AdversarialProfile:
        """
        Démarre le tracking d'un joueur pour un match.
        Charge le profil existant s'il existe.
        """
        profile = self.db.get_or_create(player_id, display_name)
        self._active_profiles[player_id] = profile
        self._active_trackers[player_id] = RealtimePatternTracker(
            port=port, window_size=self.window_size
        )
        self._session_analyses[player_id] = []
        logger.info(f"[Profiler] Tracking démarré: {player_id} (port {port})")
        return profile

    def push_frame(self, player_id: str, gamestate) -> Optional[FrameAnalysis]:
        """
        Pousse une frame dans le tracker du joueur.
        Retourne une FrameAnalysis si une mise à jour est déclenchée.
        """
        tracker = self._active_trackers.get(player_id)
        if not tracker:
            return None

        analysis = tracker.push_frame(gamestate)
        if analysis is not None:
            self._session_analyses[player_id].append(analysis)
            # Mettre à jour le profil en mémoire
            self._update_profile_from_analysis(player_id, analysis)
            return analysis
        return None

    def stop_tracking(self, player_id: str, save: bool = True) -> AdversarialProfile:
        """
        Arrête le tracking d'un joueur et sauvegarde son profil.
        """
        if player_id not in self._active_profiles:
            return self.db.get_or_create(player_id)

        # Agrégation finale
        tracker = self._active_trackers.get(player_id)
        if tracker:
            final_stats = tracker.get_aggregated_stats()
            self._update_profile_from_analysis(player_id, final_stats, final=True)

        profile = self._active_profiles[player_id]
        profile.total_games += 1

        if save:
            self.db.update(player_id, profile)
            logger.info(f"[Profiler] Profil sauvegardé: {player_id}")

        # Nettoyer
        self._active_trackers.pop(player_id, None)
        self._session_analyses.pop(player_id, None)

        return profile

    def get_current_embedding(self, player_id: str) -> np.ndarray:
        """
        Retourne l'embedding actuel du joueur (128 dims).
        Utilisé par le réseau de neurones en temps réel.
        """
        profile = self._active_profiles.get(player_id)
        if profile is None:
            profile = self.db.get_or_create(player_id)
        return profile.profile_embedding.copy()

    def get_strategic_hints(self, player_id: str) -> dict:
        """
        Retourne des conseils stratégiques basés sur le profil.
        Utilisé pour ajuster la policy en MODE 1.
        """
        profile = self._active_profiles.get(player_id)
        if not profile:
            return {}

        hints = {}
        s = profile.stats

        # Exploiter les faiblesses
        if s.l_cancel_rate < 0.5:
            hints["pressure_aerials"] = True       # mettre la pression aérienne
        if s.tech_rate < 0.5:
            hints["tech_chase_aggressively"] = True
        if s.shield_frequency > 0.6:
            hints["grab_more"] = True              # punir le shield excessif
        if s.roll_left_bias > 0.65:
            hints["cover_roll_left"] = True
        if s.roll_right_bias > 0.65:
            hints["cover_roll_right"] = True
        if s.di_consistency < 0.4:
            hints["vary_kill_moves"] = True        # DI imprévisible → varier les kills

        # Patterns de ledge
        ledge_opts = {}
        for pat_id, pat in profile.patterns.items():
            if "ledge" in pat_id:
                ledge_opts.update(pat.pattern_data)
        if ledge_opts:
            dominant = max(ledge_opts, key=ledge_opts.get)
            hints["dominant_ledge_option"] = dominant

        return hints

    # ===================================================================
    # MISE À JOUR INTERNE DU PROFIL
    # ===================================================================

    def _update_profile_from_analysis(self, player_id: str,
                                       analysis: FrameAnalysis,
                                       final: bool = False,
                                       alpha: float = 0.1):
        """
        Met à jour les stats du profil via EMA (Exponential Moving Average).
        alpha = taux d'apprentissage de la mise à jour (0.1 = lent et stable).
        """
        profile = self._active_profiles.get(player_id)
        if not profile:
            return

        s = profile.stats

        # EMA update
        def ema(old: float, new: float) -> float:
            return old * (1 - alpha) + new * alpha

        s.aerial_approach_rate = ema(s.aerial_approach_rate, analysis.aerial_approach_rate)
        s.shield_frequency     = ema(s.shield_frequency, analysis.shield_frequency)
        s.spotdodge_frequency  = ema(s.spotdodge_frequency, analysis.spotdodge_frequency)
        s.l_cancel_rate        = ema(s.l_cancel_rate, analysis.l_cancel_rate)
        s.tech_rate            = ema(s.tech_rate, analysis.tech_rate)
        s.di_direction_avg     = ema(s.di_direction_avg, analysis.di_direction_avg)
        s.di_consistency       = ema(s.di_consistency, analysis.di_consistency)

        # Biais de roll
        total_rolls = max(analysis.roll_left_count + analysis.roll_right_count, 1)
        new_left_bias  = analysis.roll_left_count / total_rolls
        new_right_bias = analysis.roll_right_count / total_rolls
        s.roll_left_bias  = ema(s.roll_left_bias, new_left_bias)
        s.roll_right_bias = ema(s.roll_right_bias, new_right_bias)

        # Patterns de ledge
        for option, count in analysis.ledge_options.items():
            if count > 0:
                profile.add_pattern(
                    f"ledge_{option}",
                    data={"option": option, "count": count},
                    confidence=min(count / 10.0, 1.0)
                )

        # Recalculer l'embedding
        profile.update_embedding()

    def get_all_profiles(self) -> List[AdversarialProfile]:
        """Retourne tous les profils actifs en mémoire."""
        return list(self._active_profiles.values())

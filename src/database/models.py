"""
Database Models — Dataclasses pour les profils joueurs et historique de matchs.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
from datetime import datetime
import numpy as np

from config import OPP_EMBED_DIM


@dataclass
class BehavioralStats:
    """Statistiques comportementales mesurées sur les matchs observés."""
    # Approaches
    aerial_approach_rate:  float = 0.0
    dash_approach_rate:    float = 0.0
    projectile_camp_rate:  float = 0.0
    wait_approach_rate:    float = 0.0

    # Défense
    shield_frequency:      float = 0.0
    spotdodge_frequency:   float = 0.0
    roll_left_bias:        float = 0.0
    roll_right_bias:       float = 0.0
    di_direction_avg:      float = 0.0   # -1.0 (gauche) à 1.0 (droite)
    di_consistency:        float = 0.0   # 1.0 = très cohérent

    # Technique
    l_cancel_rate:         float = 0.0
    tech_rate:             float = 0.0
    wavedash_frequency:    float = 0.0

    # Timing
    avg_reaction_frames:   float = 8.0   # frames de réaction moyenne humaine
    combo_break_rate:      float = 0.0

    def to_vector(self) -> np.ndarray:
        """Convertit en vecteur numpy pour le réseau."""
        return np.array([
            self.aerial_approach_rate, self.dash_approach_rate,
            self.projectile_camp_rate, self.wait_approach_rate,
            self.shield_frequency, self.spotdodge_frequency,
            self.roll_left_bias, self.roll_right_bias,
            self.di_direction_avg, self.di_consistency,
            self.l_cancel_rate, self.tech_rate, self.wavedash_frequency,
            self.avg_reaction_frames / 20.0,  # normalisé
            self.combo_break_rate,
        ], dtype=np.float32)


@dataclass
class DetectedPattern:
    """Pattern de jeu détecté automatiquement."""
    pattern_type:    str    # ex: "ledge_option", "punish_route", "di_habit"
    pattern_data:    dict   = field(default_factory=dict)
    confidence:      float  = 0.0   # [0, 1]
    occurrence_count: int   = 0
    last_seen:       Optional[datetime] = None


@dataclass
class MatchResult:
    """Résultat d'un match enregistré."""
    match_id:        Optional[int]   = None
    player1_id:      str             = ""
    player2_id:      str             = ""
    match_date:      datetime        = field(default_factory=datetime.now)
    mode:            int             = 1
    winner:          str             = ""
    p1_stocks:       int             = 0
    p2_stocks:       int             = 0
    p1_final_pct:    float           = 0.0
    p2_final_pct:    float           = 0.0
    duration_frames: int             = 0
    stage:           str             = "BATTLEFIELD"
    p1_edgeguard_rate: float         = 0.0
    p1_tech_chase_rate: float        = 0.0
    p1_l_cancel_rate: float          = 0.0
    p1_neutral_win_rate: float       = 0.0


@dataclass
class AdversarialProfile:
    """
    Profil complet d'un joueur adverse.
    Alimenté par MODE 1 (direct) et MODE 3 (observation passive).
    """
    player_id:       str

    # Stats comportementales
    stats:           BehavioralStats = field(default_factory=BehavioralStats)

    # Patterns détectés
    patterns:        Dict[str, DetectedPattern] = field(default_factory=dict)

    # Embedding condensé pour le réseau (128 dims)
    profile_embedding: np.ndarray = field(
        default_factory=lambda: np.zeros(OPP_EMBED_DIM, dtype=np.float32)
    )

    # Historique de matchs (résumé)
    match_history:   List[MatchResult] = field(default_factory=list)
    total_games:     int = 0
    games_vs_ai:     int = 0
    games_observed:  int = 0
    win_rate_vs_ai:  float = 0.0
    slippi_elo:      Optional[int] = None
    primary_char:    Optional[str] = None
    display_name:    str = ""

    def to_tensor(self) -> 'torch.Tensor':
        """Convertit le profil en tenseur pour le réseau."""
        import torch
        return torch.tensor(self.profile_embedding, dtype=torch.float32)

    def update_embedding(self):
        """
        Recalcule l'embedding depuis les stats comportementales.
        Remplit les 15 premières dims avec les stats, pad avec 0.
        """
        stats_vec = self.stats.to_vector()  # 15 dims
        embedding = np.zeros(OPP_EMBED_DIM, dtype=np.float32)
        embedding[:len(stats_vec)] = stats_vec
        self.profile_embedding = embedding

    def get_weaknesses(self) -> List[str]:
        """Retourne une liste des faiblesses détectées du joueur."""
        weaknesses = []
        s = self.stats

        if s.l_cancel_rate < 0.5:
            weaknesses.append("l_cancel_inconsistency")
        if s.di_consistency < 0.4:
            weaknesses.append("di_inconsistency")
        if s.tech_rate < 0.6:
            weaknesses.append("tech_miss")
        if s.shield_frequency > 0.7:
            weaknesses.append("shield_reliance")
        if s.roll_left_bias > 0.7 or s.roll_right_bias > 0.7:
            weaknesses.append("predictable_roll")
        if s.aerial_approach_rate > 0.8:
            weaknesses.append("aerial_approach_only")

        return weaknesses

    def add_pattern(self, pattern_type: str, data: dict, confidence: float):
        """Ajoute ou met à jour un pattern détecté."""
        if pattern_type in self.patterns:
            existing = self.patterns[pattern_type]
            existing.occurrence_count += 1
            existing.confidence = (existing.confidence * 0.9 + confidence * 0.1)
            existing.last_seen = datetime.now()
            existing.pattern_data.update(data)
        else:
            self.patterns[pattern_type] = DetectedPattern(
                pattern_type=pattern_type,
                pattern_data=data,
                confidence=confidence,
                occurrence_count=1,
                last_seen=datetime.now()
            )

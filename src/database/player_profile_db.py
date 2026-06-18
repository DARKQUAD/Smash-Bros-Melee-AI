"""
Player Profile Database — Couche d'accès SQLite.
Gère la persistance des profils joueurs, des stats et des patterns.
"""

import sqlite3
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict
from contextlib import contextmanager
import logging

from config import DB_PATH, MODEL_VERSION
from src.database.models import (
    AdversarialProfile, BehavioralStats, DetectedPattern, MatchResult
)

logger = logging.getLogger(__name__)


class PlayerProfileDB:
    """
    Interface SQLite pour les profils joueurs.
    Thread-safe avec connection pooling minimal via contextmanager.
    """

    def __init__(self, db_path: str = str(DB_PATH)):
        self.db_path = db_path
        self._init_db()

    def _init_db(self):
        """Initialise la base de données avec le schéma."""
        schema_path = Path(__file__).parent / "schema.sql"
        with self._conn() as conn:
            if schema_path.exists():
                with open(schema_path) as f:
                    conn.executescript(f.read())
            else:
                self._create_tables_inline(conn)
        logger.info(f"[DB] Base de données initialisée: {self.db_path}")

    @contextmanager
    def _conn(self):
        """Context manager pour les connexions SQLite."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception as e:
            conn.rollback()
            logger.error(f"[DB] Erreur: {e}")
            raise
        finally:
            conn.close()

    # ===================================================================
    # JOUEURS — CRUD
    # ===================================================================

    def get_or_create(self, player_id: str,
                      display_name: str = "") -> AdversarialProfile:
        """Retourne le profil d'un joueur ou le crée s'il n'existe pas."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT * FROM players WHERE id = ?", (player_id,)
            ).fetchone()

            if not row:
                conn.execute("""
                    INSERT INTO players (id, display_name)
                    VALUES (?, ?)
                """, (player_id, display_name or player_id))
                logger.info(f"[DB] Nouveau joueur créé: {player_id}")
                return AdversarialProfile(
                    player_id=player_id,
                    display_name=display_name or player_id
                )

            profile = AdversarialProfile(
                player_id=player_id,
                display_name=row["display_name"],
                total_games=row["total_games"],
                games_vs_ai=row["games_vs_ai"],
                games_observed=row["games_observed"],
                win_rate_vs_ai=row["win_rate_vs_ai"],
                slippi_elo=row["slippi_elo"],
                primary_char=row["primary_char"],
            )

        # Charger l'embedding le plus récent
        profile.profile_embedding = self._load_embedding(player_id)

        # Charger les stats comportementales
        profile.stats = self._load_latest_stats(player_id)

        # Charger les patterns
        profile.patterns = self._load_patterns(player_id)

        return profile

    def update(self, player_id: str, profile: AdversarialProfile):
        """Sauvegarde le profil mis à jour."""
        now = datetime.now().isoformat()

        with self._conn() as conn:
            # Mise à jour joueur
            conn.execute("""
                UPDATE players SET
                    display_name = ?,
                    updated_at = ?,
                    total_games = ?,
                    games_vs_ai = ?,
                    games_observed = ?,
                    win_rate_vs_ai = ?,
                    slippi_elo = ?,
                    primary_char = ?
                WHERE id = ?
            """, (
                profile.display_name, now,
                profile.total_games, profile.games_vs_ai,
                profile.games_observed, profile.win_rate_vs_ai,
                profile.slippi_elo, profile.primary_char,
                player_id
            ))

            # Sauvegarder les stats comportementales
            s = profile.stats
            conn.execute("""
                INSERT INTO behavioral_stats (
                    player_id, aerial_approach_rate, dash_approach_rate,
                    projectile_camp_rate, wait_approach_rate,
                    shield_frequency, spotdodge_frequency,
                    roll_left_bias, roll_right_bias,
                    di_direction_avg, di_consistency,
                    l_cancel_rate, tech_rate, wavedash_frequency,
                    avg_reaction_frames, combo_break_rate
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                player_id,
                s.aerial_approach_rate, s.dash_approach_rate,
                s.projectile_camp_rate, s.wait_approach_rate,
                s.shield_frequency, s.spotdodge_frequency,
                s.roll_left_bias, s.roll_right_bias,
                s.di_direction_avg, s.di_consistency,
                s.l_cancel_rate, s.tech_rate, s.wavedash_frequency,
                s.avg_reaction_frames, s.combo_break_rate
            ))

            # Sauvegarder l'embedding
            profile.update_embedding()
            embedding_bytes = profile.profile_embedding.tobytes()
            conn.execute("""
                INSERT OR REPLACE INTO profile_embeddings
                    (player_id, recorded_at, embedding_blob, model_version)
                VALUES (?, ?, ?, ?)
            """, (player_id, now, embedding_bytes, MODEL_VERSION))

            # Sauvegarder les patterns
            for ptype, pat in profile.patterns.items():
                conn.execute("""
                    INSERT OR REPLACE INTO detected_patterns
                        (player_id, pattern_type, pattern_data,
                         confidence, occurrence_count, last_seen)
                    VALUES (?, ?, ?, ?, ?, ?)
                """, (
                    player_id, ptype,
                    json.dumps(pat.pattern_data),
                    pat.confidence, pat.occurrence_count,
                    pat.last_seen.isoformat() if pat.last_seen else now
                ))

        logger.debug(f"[DB] Profil mis à jour: {player_id}")

    # ===================================================================
    # MATCHS
    # ===================================================================

    def save_match(self, result: MatchResult) -> int:
        """Enregistre un match. Returns: match_id."""
        with self._conn() as conn:
            cur = conn.execute("""
                INSERT INTO match_history (
                    player1_id, player2_id, match_date, mode, winner,
                    p1_stocks, p2_stocks, p1_final_pct, p2_final_pct,
                    duration_frames, stage,
                    p1_edgeguard_rate, p1_tech_chase_rate,
                    p1_l_cancel_rate, p1_neutral_win_rate
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                result.player1_id, result.player2_id,
                result.match_date.isoformat(), result.mode, result.winner,
                result.p1_stocks, result.p2_stocks,
                result.p1_final_pct, result.p2_final_pct,
                result.duration_frames, result.stage,
                result.p1_edgeguard_rate, result.p1_tech_chase_rate,
                result.p1_l_cancel_rate, result.p1_neutral_win_rate
            ))

            # Mise à jour compteurs joueur
            conn.execute("""
                UPDATE players SET
                    total_games = total_games + 1,
                    games_vs_ai = games_vs_ai + CASE WHEN ? IN (1,4) THEN 1 ELSE 0 END
                WHERE id = ?
            """, (result.mode, result.player1_id))

            return cur.lastrowid

    def get_recent_matches(self, player_id: Optional[str] = None,
                           n: int = 100) -> List[MatchResult]:
        """Retourne les N derniers matchs (optionnellement filtrés par joueur)."""
        with self._conn() as conn:
            if player_id:
                rows = conn.execute("""
                    SELECT * FROM match_history
                    WHERE player1_id = ? OR player2_id = ?
                    ORDER BY match_date DESC LIMIT ?
                """, (player_id, player_id, n)).fetchall()
            else:
                rows = conn.execute("""
                    SELECT * FROM match_history
                    ORDER BY match_date DESC LIMIT ?
                """, (n,)).fetchall()

        return [self._row_to_match(r) for r in rows]

    def get_win_rate(self, player_id: str, vs: str = "AI") -> float:
        """Calcule le taux de victoire d'un joueur contre l'IA ou un autre joueur."""
        with self._conn() as conn:
            row = conn.execute("""
                SELECT
                    COUNT(*) as total,
                    SUM(CASE WHEN winner = ? THEN 1 ELSE 0 END) as wins
                FROM match_history
                WHERE player1_id = ? AND mode IN (1, 4)
            """, (player_id, player_id)).fetchone()

        if not row or row["total"] == 0:
            return 0.5
        return row["wins"] / row["total"]

    # ===================================================================
    # CHARGEMENT HELPERS
    # ===================================================================

    def _load_embedding(self, player_id: str) -> np.ndarray:
        from config import OPP_EMBED_DIM
        with self._conn() as conn:
            row = conn.execute("""
                SELECT embedding_blob FROM profile_embeddings
                WHERE player_id = ?
                ORDER BY recorded_at DESC LIMIT 1
            """, (player_id,)).fetchone()
        if row:
            return np.frombuffer(row["embedding_blob"], dtype=np.float32).copy()
        return np.zeros(OPP_EMBED_DIM, dtype=np.float32)

    def _load_latest_stats(self, player_id: str) -> BehavioralStats:
        with self._conn() as conn:
            row = conn.execute("""
                SELECT * FROM behavioral_stats
                WHERE player_id = ?
                ORDER BY id DESC LIMIT 1
            """, (player_id,)).fetchone()
        if not row:
            return BehavioralStats()
        return BehavioralStats(
            aerial_approach_rate=row["aerial_approach_rate"],
            dash_approach_rate=row["dash_approach_rate"],
            projectile_camp_rate=row["projectile_camp_rate"],
            wait_approach_rate=row["wait_approach_rate"],
            shield_frequency=row["shield_frequency"],
            spotdodge_frequency=row["spotdodge_frequency"],
            roll_left_bias=row["roll_left_bias"],
            roll_right_bias=row["roll_right_bias"],
            di_direction_avg=row["di_direction_avg"],
            di_consistency=row["di_consistency"],
            l_cancel_rate=row["l_cancel_rate"],
            tech_rate=row["tech_rate"],
            wavedash_frequency=row["wavedash_frequency"],
            avg_reaction_frames=row["avg_reaction_frames"],
            combo_break_rate=row["combo_break_rate"],
        )

    def _load_patterns(self, player_id: str) -> Dict[str, DetectedPattern]:
        with self._conn() as conn:
            rows = conn.execute("""
                SELECT * FROM detected_patterns WHERE player_id = ?
            """, (player_id,)).fetchall()
        patterns = {}
        for r in rows:
            try:
                data = json.loads(r["pattern_data"])
            except Exception:
                data = {}
            patterns[r["pattern_type"]] = DetectedPattern(
                pattern_type=r["pattern_type"],
                pattern_data=data,
                confidence=r["confidence"],
                occurrence_count=r["occurrence_count"],
                last_seen=datetime.fromisoformat(r["last_seen"]) if r["last_seen"] else None
            )
        return patterns

    def _row_to_match(self, row) -> MatchResult:
        return MatchResult(
            match_id=row["id"],
            player1_id=row["player1_id"],
            player2_id=row["player2_id"],
            match_date=datetime.fromisoformat(row["match_date"]),
            mode=row["mode"],
            winner=row["winner"] or "",
            p1_stocks=row["p1_stocks"],
            p2_stocks=row["p2_stocks"],
            p1_final_pct=row["p1_final_pct"],
            p2_final_pct=row["p2_final_pct"],
            duration_frames=row["duration_frames"],
            stage=row["stage"],
            p1_edgeguard_rate=row["p1_edgeguard_rate"],
            p1_tech_chase_rate=row["p1_tech_chase_rate"],
            p1_l_cancel_rate=row["p1_l_cancel_rate"],
            p1_neutral_win_rate=row["p1_neutral_win_rate"],
        )

    def list_players(self) -> List[Dict]:
        """Liste tous les joueurs avec résumé."""
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM player_summary").fetchall()
        return [dict(r) for r in rows]

    def _create_tables_inline(self, conn):
        """Fallback si schema.sql n'est pas trouvé."""
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS players (
                id TEXT PRIMARY KEY, display_name TEXT DEFAULT '',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                updated_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                total_games INTEGER DEFAULT 0, games_vs_ai INTEGER DEFAULT 0,
                games_observed INTEGER DEFAULT 0, win_rate_vs_ai REAL DEFAULT 0.0,
                slippi_elo INTEGER, primary_char TEXT
            );
            CREATE TABLE IF NOT EXISTS match_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                player1_id TEXT, player2_id TEXT, match_date DATETIME DEFAULT CURRENT_TIMESTAMP,
                mode INTEGER DEFAULT 1, winner TEXT,
                p1_stocks INTEGER DEFAULT 0, p2_stocks INTEGER DEFAULT 0,
                p1_final_pct REAL DEFAULT 0.0, p2_final_pct REAL DEFAULT 0.0,
                duration_frames INTEGER DEFAULT 0, stage TEXT DEFAULT 'BATTLEFIELD',
                p1_edgeguard_rate REAL DEFAULT 0.0, p1_tech_chase_rate REAL DEFAULT 0.0,
                p1_l_cancel_rate REAL DEFAULT 0.0, p1_neutral_win_rate REAL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS behavioral_stats (
                id INTEGER PRIMARY KEY AUTOINCREMENT, player_id TEXT,
                recorded_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                aerial_approach_rate REAL DEFAULT 0.0, dash_approach_rate REAL DEFAULT 0.0,
                projectile_camp_rate REAL DEFAULT 0.0, wait_approach_rate REAL DEFAULT 0.0,
                shield_frequency REAL DEFAULT 0.0, spotdodge_frequency REAL DEFAULT 0.0,
                roll_left_bias REAL DEFAULT 0.0, roll_right_bias REAL DEFAULT 0.0,
                di_direction_avg REAL DEFAULT 0.0, di_consistency REAL DEFAULT 0.0,
                l_cancel_rate REAL DEFAULT 0.0, tech_rate REAL DEFAULT 0.0,
                wavedash_frequency REAL DEFAULT 0.0, avg_reaction_frames REAL DEFAULT 8.0,
                combo_break_rate REAL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS profile_embeddings (
                player_id TEXT, recorded_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                embedding_blob BLOB, model_version TEXT DEFAULT '1.0.0',
                PRIMARY KEY (player_id, recorded_at)
            );
            CREATE TABLE IF NOT EXISTS detected_patterns (
                player_id TEXT, pattern_type TEXT, pattern_data TEXT DEFAULT '{}',
                confidence REAL DEFAULT 0.0, occurrence_count INTEGER DEFAULT 0,
                last_seen DATETIME DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (player_id, pattern_type)
            );
        """)

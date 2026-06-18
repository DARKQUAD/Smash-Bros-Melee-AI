-- ============================================================
-- SSBM AI — Schéma de base de données SQLite
-- Profils joueurs, historique de matchs, patterns détectés
-- ============================================================

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ============================================================
-- JOUEURS
-- ============================================================
CREATE TABLE IF NOT EXISTS players (
    id               TEXT PRIMARY KEY,
    display_name     TEXT NOT NULL DEFAULT '',
    created_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at       DATETIME DEFAULT CURRENT_TIMESTAMP,
    total_games      INTEGER DEFAULT 0,
    games_vs_ai      INTEGER DEFAULT 0,
    games_observed   INTEGER DEFAULT 0,
    win_rate_vs_ai   REAL DEFAULT 0.0,
    slippi_elo       INTEGER,
    primary_char     TEXT
);

-- ============================================================
-- STATISTIQUES COMPORTEMENTALES
-- (une entrée par session d'analyse)
-- ============================================================
CREATE TABLE IF NOT EXISTS behavioral_stats (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id             TEXT NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    recorded_at           DATETIME DEFAULT CURRENT_TIMESTAMP,

    -- Approches
    aerial_approach_rate  REAL DEFAULT 0.0,
    dash_approach_rate    REAL DEFAULT 0.0,
    projectile_camp_rate  REAL DEFAULT 0.0,
    wait_approach_rate    REAL DEFAULT 0.0,

    -- Défense
    shield_frequency      REAL DEFAULT 0.0,
    spotdodge_frequency   REAL DEFAULT 0.0,
    roll_left_bias        REAL DEFAULT 0.0,
    roll_right_bias       REAL DEFAULT 0.0,
    di_direction_avg      REAL DEFAULT 0.0,
    di_consistency        REAL DEFAULT 0.0,

    -- Technique
    l_cancel_rate         REAL DEFAULT 0.0,
    tech_rate             REAL DEFAULT 0.0,
    wavedash_frequency    REAL DEFAULT 0.0,

    -- Timing
    avg_reaction_frames   REAL DEFAULT 8.0,
    combo_break_rate      REAL DEFAULT 0.0
);

-- ============================================================
-- EMBEDDINGS DE PROFIL (vecteurs 128-dim pour le réseau)
-- ============================================================
CREATE TABLE IF NOT EXISTS profile_embeddings (
    player_id        TEXT NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    recorded_at      DATETIME DEFAULT CURRENT_TIMESTAMP,
    embedding_blob   BLOB NOT NULL,         -- np.ndarray sérialisé float32
    model_version    TEXT DEFAULT '1.0.0',
    PRIMARY KEY (player_id, recorded_at)
);

-- ============================================================
-- HISTORIQUE DE MATCHS
-- ============================================================
CREATE TABLE IF NOT EXISTS match_history (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    player1_id            TEXT NOT NULL,
    player2_id            TEXT NOT NULL,
    match_date            DATETIME DEFAULT CURRENT_TIMESTAMP,
    mode                  INTEGER NOT NULL CHECK (mode IN (1,2,3,4)),
    winner                TEXT,
    p1_stocks             INTEGER DEFAULT 0,
    p2_stocks             INTEGER DEFAULT 0,
    p1_final_pct          REAL DEFAULT 0.0,
    p2_final_pct          REAL DEFAULT 0.0,
    duration_frames       INTEGER DEFAULT 0,
    stage                 TEXT DEFAULT 'BATTLEFIELD',
    p1_edgeguard_rate     REAL DEFAULT 0.0,
    p1_tech_chase_rate    REAL DEFAULT 0.0,
    p1_l_cancel_rate      REAL DEFAULT 0.0,
    p1_neutral_win_rate   REAL DEFAULT 0.0
);

-- ============================================================
-- PATTERNS DÉTECTÉS
-- ============================================================
CREATE TABLE IF NOT EXISTS detected_patterns (
    player_id         TEXT NOT NULL REFERENCES players(id) ON DELETE CASCADE,
    pattern_type      TEXT NOT NULL,
    pattern_data      TEXT DEFAULT '{}',    -- JSON
    confidence        REAL DEFAULT 0.0,
    occurrence_count  INTEGER DEFAULT 0,
    last_seen         DATETIME DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (player_id, pattern_type)
);

-- ============================================================
-- INDEX POUR REQUÊTES RAPIDES
-- ============================================================
CREATE INDEX IF NOT EXISTS idx_match_p1     ON match_history(player1_id);
CREATE INDEX IF NOT EXISTS idx_match_p2     ON match_history(player2_id);
CREATE INDEX IF NOT EXISTS idx_match_date   ON match_history(match_date);
CREATE INDEX IF NOT EXISTS idx_match_mode   ON match_history(mode);
CREATE INDEX IF NOT EXISTS idx_patterns_pid ON detected_patterns(player_id);
CREATE INDEX IF NOT EXISTS idx_stats_pid    ON behavioral_stats(player_id);
CREATE INDEX IF NOT EXISTS idx_embed_pid    ON profile_embeddings(player_id);

-- ============================================================
-- VUES PRATIQUES
-- ============================================================
CREATE VIEW IF NOT EXISTS player_summary AS
SELECT
    p.id,
    p.display_name,
    p.total_games,
    p.win_rate_vs_ai,
    p.slippi_elo,
    p.primary_char,
    bs.l_cancel_rate,
    bs.tech_rate,
    bs.avg_reaction_frames,
    bs.di_consistency
FROM players p
LEFT JOIN behavioral_stats bs ON bs.player_id = p.id
    AND bs.id = (
        SELECT MAX(id) FROM behavioral_stats WHERE player_id = p.id
    );

CREATE VIEW IF NOT EXISTS recent_matches AS
SELECT
    m.*,
    p1.display_name AS p1_name,
    p2.display_name AS p2_name
FROM match_history m
LEFT JOIN players p1 ON p1.id = m.player1_id
LEFT JOIN players p2 ON p2.id = m.player2_id
ORDER BY m.match_date DESC;

"""Leak-free data preparation for LSTM next-M-minute goal prediction.

Only three tables produced by the scraper pipeline are needed:
    1. ``events``     — pitch coordinates, touches, passes, shots, cards, goals.
    2. ``team_stats`` — per-minute ``possession`` counts and ``clearances``.
    3. ``metadata``   — home/away team IDs and names for each match.

Why this compact 20-feature set?
    Across 240 matches in ``output/combined/``, combining spatial pressure from
    ``events`` with ``team_stats`` possession share and clearances captured
    nearly all of the predictive signal (5-fold match-grouped ROC-AUC ~0.595),
    while dumping ~100 redundant features from all tables hurt generalization.
"""

from __future__ import annotations

import argparse
import logging
import math
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import duckdb
import numpy as np
import pandas as pd
from rich.progress import Progress

from src.logging_utils import (
    add_logging_args,
    create_progress,
    ensure_logging,
    progress_task,
    setup_logging,
)
from src.lstm_config import LSTMConfig, load_lstm_config, resolve_project_path

logger = logging.getLogger(__name__)
_PROGRESS_BATCH_SIZE = 32


@contextmanager
def _maybe_progress(
    progress: Progress | None,
    show_progress: bool,
) -> Generator[Progress | None]:
    """Yield an existing progress bar, create a scoped one, or yield ``None``."""
    if progress is not None:
        yield progress
        return
    if not show_progress:
        yield None
        return
    with create_progress() as scoped:
        yield scoped


# ---------------------------------------------------------------------------
# Compact, causal 26-feature catalogue (22 in-match + 4 pre-match ClubElo)
# ---------------------------------------------------------------------------


FEATURE_NAMES: tuple[str, ...] = (
    # 1. Minute-t dynamic activity (10 features)
    "box_touches",
    "opp_box_touches",
    "box_entries",
    "final_third_touches",
    "passes_final_third_acc",
    "shots_in_box",
    "xg_proxy",
    "key_passes",
    "high_recoveries",
    "opp_own_third_turnovers",
    # 2. Short-term 5-minute rolling momentum (2 features)
    "box_touches_5m",
    "shots_in_box_5m",
    # 3. Match-to-date running dominance up to minute t (6 features)
    "box_touches_rate",
    "box_entries_diff_rate",
    "poss_share_cum",
    "field_tilt_cum",
    "avg_x_diff_cum",
    "clearances_diff_rate",
    # 4. Live game state & clock at minute t (4 features)
    "score_diff",
    "man_advantage",
    "minute_norm",
    "is_home",
    # 5. Pre-match team strength context from ClubElo (4 features)
    "elo_diff",
    "team_elo_norm",
    "golo_diff",
    "has_elo",
)

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "box_touches": "Own touches inside opponent penalty box in minute t (x>=83, 21<=y<=79).",
    "opp_box_touches": "Opponent touches inside our penalty box in minute t.",
    "box_entries": (
        "Own events ending in opponent penalty box in minute t (end_x>=83, 21<=end_y<=79)."
    ),
    "final_third_touches": "Own touches in attacking third in minute t (x>=66).",
    "passes_final_third_acc": "Own successful passes ending in attacking third in minute t.",
    "shots_in_box": "Own shots taken from inside the penalty box in minute t.",
    "xg_proxy": "Geometric shot-quality sum in minute t (distance, big chance, header, penalty).",
    "key_passes": "Own key passes creating a shot in minute t.",
    "high_recoveries": "Own ball recoveries in attacking half (x>=60) in minute t.",
    "opp_own_third_turnovers": (
        "Opponent failed passes or dispossessions in their own third (x<=35)."
    ),
    "box_touches_5m": "Rolling 5-minute sum of own penalty-box touches in [t-4..t] (same half).",
    "shots_in_box_5m": "Rolling 5-minute sum of own shots inside the box in [t-4..t] (same half).",
    "box_touches_rate": "Cumulative own penalty-box touches per minute played up to t.",
    "box_entries_diff_rate": "Cumulative (own - opponent) box entries per minute played up to t.",
    "poss_share_cum": "Cumulative possession share from team_stats: own / (own + opp).",
    "field_tilt_cum": "Cumulative share of accurate final-third passes: own / (own + opp).",
    "avg_x_diff_cum": "Running match-to-date difference in average event x (own - opponent).",
    "clearances_diff_rate": (
        "Cumulative (opp - own) clearances per minute (high = opponent under siege)."
    ),
    "score_diff": (
        "Live goal difference (goals_for - goals_against) at minute t (own goals flipped)."
    ),
    "man_advantage": "Red-card advantage at minute t (opponent red cards - own red cards).",
    "minute_norm": "Expanded match minute divided by 90.0.",
    "is_home": "1.0 if this row is for the home team, 0.0 for the away team.",
    "elo_diff": "Pre-match ClubElo rating difference (own - opponent); 0.0 when unavailable.",
    "team_elo_norm": "Pre-match own Elo centered as (own_elo - 1500) / 200; 0.0 when unavailable.",
    "golo_diff": "Pre-match ClubElo goal-expectancy difference (own - opponent); 0.0 if missing.",
    "has_elo": "1.0 when both teams have pre-match ClubElo ratings, 0.0 when neutrally imputed.",
}

META_COLUMNS: tuple[str, ...] = (
    "match_id",
    "team_id",
    "team_name",
    "opp_team_name",
    "is_home",
    "period_value",
    "minute",
    "score_diff",
)

AUX_TARGET_NAMES: tuple[str, ...] = ("shot_in_box_next_m", "high_xg_next_m")
HIGH_XG_THRESHOLD: float = 0.15


@dataclass
class SequenceSplit:
    """One train, validation, or test split ready for PyTorch DataLoader."""

    x: np.ndarray  # shape: (num_samples, sequence_length, num_features), float32
    y: np.ndarray  # shape: (num_samples,), float32 in {0.0, 1.0}
    meta: pd.DataFrame  # alignment metadata (match_id, team_id, period_value, minute, ...)
    y_aux: np.ndarray | None = None  # shape: (num_samples, num_aux_targets), float32


@dataclass
class LSTMDatasetBundle:
    """Complete bundle returned by ``prepare_lstm_dataset``."""

    train: SequenceSplit
    val: SequenceSplit
    test: SequenceSplit
    feature_names: tuple[str, ...]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    sequence_length: int
    horizon_minutes: int
    aux_target_names: tuple[str, ...] = ()
    val_ratio: float | None = None
    test_ratio: float | None = None
    seed: int | None = None
    num_source_matches: int | None = None
    high_xg_threshold: float | None = None


# ---------------------------------------------------------------------------
# Static SQL templates (parameterized with `?` — never f-string interpolated)
# ---------------------------------------------------------------------------

_CREATE_TABLE_SQL: dict[str, str] = {
    "events": """
        CREATE OR REPLACE TABLE events AS
        SELECT
            match_id, period_value, team_id, expanded_minute, event_type, outcome_type,
            is_touch, is_shot, is_goal, is_own_goal, is_big_chance, is_key_pass,
            is_penalty, is_red_card, is_second_yellow_card, body_part,
            x, y, end_x, end_y
        FROM read_csv_auto(?, header=True, union_by_name=True, ignore_errors=False)
    """,
    "team_stats": """
        CREATE OR REPLACE TABLE team_stats AS
        SELECT match_id, team_id, stat_name, minute, value
        FROM read_csv_auto(?, header=True, union_by_name=True, ignore_errors=False)
    """,
    "metadata": """
        CREATE OR REPLACE TABLE metadata AS
        SELECT match_id, home_team_id, away_team_id, home_team_name, away_team_name
        FROM read_csv_auto(?, header=True, union_by_name=True, ignore_errors=False)
    """,
}

_CREATE_EMPTY_MATCH_ELO_SQL = """
CREATE OR REPLACE TABLE match_elo (
    match_id BIGINT,
    home_elo DOUBLE,
    away_elo DOUBLE,
    home_golo DOUBLE,
    away_golo DOUBLE,
    has_both_elo BOOLEAN
)
"""

_CREATE_MATCH_ELO_FROM_CSV_SQL = """
CREATE OR REPLACE TABLE match_elo AS
SELECT
    match_id::BIGINT AS match_id,
    TRY_CAST(home_elo AS DOUBLE) AS home_elo,
    TRY_CAST(away_elo AS DOUBLE) AS away_elo,
    TRY_CAST(home_golo AS DOUBLE) AS home_golo,
    TRY_CAST(away_golo AS DOUBLE) AS away_golo,
    COALESCE(has_both_elo::BOOLEAN, FALSE) AS has_both_elo
FROM read_csv_auto(?, header=True)
"""

_PANEL_MACROS_SQL = """
CREATE OR REPLACE TEMP MACRO in_box(px, py) AS
    (px >= 83.0 AND py BETWEEN 21.0 AND 79.0);

CREATE OR REPLACE TEMP MACRO safe_share(a, b) AS
    (COALESCE(a::DOUBLE / NULLIF((a + b)::DOUBLE, 0.0), 0.5)::DOUBLE);

CREATE OR REPLACE TEMP MACRO shot_xg(px, py, is_big_chance, is_penalty, body_part) AS (
    CASE
        WHEN is_penalty THEN 0.76
        ELSE 1.0 / (1.0 + EXP(-(
            -0.6
            - 0.12 * SQRT(
                POWER((100.0 - COALESCE(px, 85.0)) * 1.05, 2)
                + POWER((50.0 - COALESCE(py, 50.0)) * 0.68, 2)
            )
            + 1.4 * is_big_chance::INT
            - 0.6 * IF(body_part = 'Head', 1, 0)
        )))
    END
);
"""

# Important data nuances handled inside _PANEL_SQL:
# 1. Only regular halves (period_value IN (1, 2)) are included; extra time and
#    penalty shootouts are excluded.
# 2. `team_stats` values (`possession`, `clearances`) are ALREADY per-minute
#    increments, so we SUM them directly (never take LAG differences).
# 3. `team_stats.minute` matches `events.expanded_minute`.
# 4. Own goals (`is_own_goal = TRUE`) are credited to `opp_team_id` so the
#    scoring beneficiary gets both the future goal target and `score_diff` +1.
_PANEL_SQL = """
WITH regular_events AS (
    SELECT
        match_id::BIGINT AS match_id,
        period_value::INT AS period_value,
        team_id::BIGINT AS team_id,
        expanded_minute::INT AS t,
        event_type,
        outcome_type,
        body_part,
        COLUMNS(['x', 'y', 'end_x', 'end_y'])::DOUBLE,
        COALESCE(
            COLUMNS([
                'is_touch', 'is_shot', 'is_goal', 'is_own_goal',
                'is_big_chance', 'is_key_pass', 'is_penalty'
            ])::BOOLEAN,
            FALSE
        ),
        COALESCE(is_red_card::BOOLEAN, FALSE)
            OR COALESCE(is_second_yellow_card::BOOLEAN, FALSE) AS is_red
    FROM events
    WHERE period_value::INT IN (1, 2) AND expanded_minute IS NOT NULL
),
half_bounds AS (
    SELECT
        match_id,
        period_value,
        MIN(t) AS min_t,
        MAX(t) AS max_t
    FROM regular_events
    GROUP BY ALL
),
teams AS (
    SELECT
        m.match_id::BIGINT AS match_id,
        IF(s.h, m.home_team_id, m.away_team_id)::BIGINT AS team_id,
        IF(s.h, m.away_team_id, m.home_team_id)::BIGINT AS opp_team_id,
        IF(s.h, m.home_team_name, m.away_team_name)::VARCHAR AS team_name,
        IF(s.h, m.away_team_name, m.home_team_name)::VARCHAR AS opp_team_name,
        IF(s.h, 1.0, 0.0)::DOUBLE AS is_home,
        TRY_CAST(IF(s.h, e.home_elo, e.away_elo) AS DOUBLE) AS own_elo,
        TRY_CAST(IF(s.h, e.away_elo, e.home_elo) AS DOUBLE) AS opp_elo,
        TRY_CAST(IF(s.h, e.home_golo, e.away_golo) AS DOUBLE) AS own_golo,
        TRY_CAST(IF(s.h, e.away_golo, e.home_golo) AS DOUBLE) AS opp_golo,
        COALESCE(
            e.has_both_elo::BOOLEAN AND ISFINITE(own_elo) AND ISFINITE(opp_elo),
            FALSE
        ) AS elo_ok,
        COALESCE(elo_ok AND ISFINITE(own_golo) AND ISFINITE(opp_golo), FALSE) AS golo_ok,
        IF(elo_ok, own_elo - opp_elo, 0.0)::DOUBLE AS elo_diff,
        IF(elo_ok, (own_elo - 1500.0) / 200.0, 0.0)::DOUBLE AS team_elo_norm,
        IF(golo_ok, own_golo - opp_golo, 0.0)::DOUBLE AS golo_diff,
        IF(elo_ok, 1.0, 0.0)::DOUBLE AS has_elo
    FROM metadata m
    CROSS JOIN (VALUES (TRUE), (FALSE)) AS s(h)
    LEFT JOIN match_elo e
        ON m.match_id::BIGINT = e.match_id::BIGINT
),
grid AS (
    SELECT
        hb.period_value,
        tm.* EXCLUDE (own_elo, opp_elo, own_golo, opp_golo, elo_ok, golo_ok),
        gs.t
    FROM half_bounds hb
    JOIN teams tm USING (match_id)
    CROSS JOIN LATERAL generate_series(hb.min_t, hb.max_t) AS gs(t)
),
ev_min AS (
    SELECT
        match_id,
        period_value,
        team_id,
        t,
        AVG(x) AS ev_avg_x,
        COUNT(*) FILTER (WHERE is_touch AND in_box(x, y)) AS box_touches,
        COUNT(*) FILTER (WHERE in_box(end_x, end_y)) AS box_entries,
        COUNT(*) FILTER (WHERE is_touch AND x >= 66.0) AS final_third_touches,
        COUNT(*) FILTER (
            WHERE event_type = 'Pass' AND outcome_type = 'Successful' AND end_x >= 66.0
        ) AS passes_final_third_acc,
        COUNT(*) FILTER (WHERE is_shot AND in_box(x, y)) AS shots_in_box,
        COALESCE(
            SUM(shot_xg(x, y, is_big_chance, is_penalty, body_part)) FILTER (WHERE is_shot),
            0.0
        ) AS xg_proxy,
        COUNT(*) FILTER (WHERE is_key_pass) AS key_passes,
        COUNT(*) FILTER (WHERE event_type = 'BallRecovery' AND x >= 60.0) AS high_recoveries,
        COUNT(*) FILTER (
            WHERE (
                (event_type = 'Pass' AND outcome_type = 'Unsuccessful')
                OR event_type = 'Dispossessed'
            ) AND x <= 35.0
        ) AS own_third_turnovers,
        COUNT(*) FILTER (WHERE is_red) AS red_cards,
        COUNT(*) FILTER (WHERE is_goal AND NOT is_own_goal) AS own_goals_for,
        COUNT(*) FILTER (WHERE is_goal AND is_own_goal) AS own_goals_conceded
    FROM regular_events
    GROUP BY ALL
),
ts_min AS (
    SELECT
        match_id::BIGINT AS match_id,
        team_id::BIGINT AS team_id,
        minute::INT AS t,
        COALESCE(MAX(value::DOUBLE) FILTER (WHERE stat_name = 'possession'), 0.0) AS poss_cnt,
        COALESCE(MAX(value::DOUBLE) FILTER (WHERE stat_name = 'clearances'), 0.0) AS clearances
    FROM team_stats
    WHERE stat_name IN ('possession', 'clearances') AND minute IS NOT NULL
    GROUP BY ALL
),
team_cum AS (
    SELECT
        g.*,
        GREATEST(g.t::DOUBLE + 1.0, 1.0) AS elapsed_mins,
        COALESCE(ev.own_goals_for, 0)::INT AS own_goals_for,
        COALESCE(ev.own_goals_conceded, 0)::INT AS own_goals_conceded,
        COALESCE(ev.box_touches, 0)::DOUBLE AS box_touches,
        COALESCE(ev.box_entries, 0)::DOUBLE AS box_entries,
        COALESCE(ev.final_third_touches, 0)::DOUBLE AS final_third_touches,
        COALESCE(ev.passes_final_third_acc, 0)::DOUBLE AS passes_final_third_acc,
        COALESCE(ev.shots_in_box, 0)::DOUBLE AS shots_in_box,
        COALESCE(ev.xg_proxy, 0.0)::DOUBLE AS xg_proxy,
        COALESCE(ev.key_passes, 0)::DOUBLE AS key_passes,
        COALESCE(ev.high_recoveries, 0)::DOUBLE AS high_recoveries,
        COALESCE(ev.own_third_turnovers, 0)::DOUBLE AS own_third_turnovers,
        SUM(COALESCE(ev.box_touches, 0)::DOUBLE) OVER wm AS box_touches_cum,
        SUM(COALESCE(ev.box_entries, 0)::DOUBLE) OVER wm AS box_entries_cum,
        SUM(COALESCE(ev.passes_final_third_acc, 0)::DOUBLE) OVER wm AS passes_f3_acc_cum,
        SUM(COALESCE(ts.poss_cnt, 0.0)) OVER wm AS poss_cum,
        SUM(COALESCE(ts.clearances, 0.0)) OVER wm AS clearances_cum,
        COALESCE(AVG(ev.ev_avg_x) OVER wm, 50.0)::DOUBLE AS avg_x_cum,
        SUM(COALESCE(ev.own_goals_for, 0)) OVER wm AS own_goals_for_cum,
        SUM(COALESCE(ev.own_goals_conceded, 0)) OVER wm AS own_goals_conceded_cum,
        SUM(COALESCE(ev.red_cards, 0)) OVER wm AS red_cards_cum,
        SUM(COALESCE(ev.box_touches, 0)::DOUBLE) OVER w5 AS box_touches_5m,
        SUM(COALESCE(ev.shots_in_box, 0)::DOUBLE) OVER w5 AS shots_in_box_5m
    FROM grid g
    LEFT JOIN ev_min ev USING (match_id, period_value, team_id, t)
    LEFT JOIN ts_min ts USING (match_id, team_id, t)
    WINDOW
        wm AS (
            PARTITION BY g.match_id, g.team_id
            ORDER BY g.period_value, g.t
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ),
        w5 AS (
            PARTITION BY g.match_id, g.team_id, g.period_value
            ORDER BY g.t
            ROWS BETWEEN 4 PRECEDING AND CURRENT ROW
        )
)
SELECT
    me.match_id,
    me.period_value,
    me.team_id,
    me.team_name,
    me.opp_team_name,
    me.t,
    (me.own_goals_for + opp.own_goals_conceded)::INT AS goals_scored,
    -- Minute-t dynamic activity (10 features)
    me.box_touches,
    opp.box_touches AS opp_box_touches,
    me.box_entries,
    me.final_third_touches,
    me.passes_final_third_acc,
    me.shots_in_box,
    me.xg_proxy,
    me.key_passes,
    me.high_recoveries,
    opp.own_third_turnovers AS opp_own_third_turnovers,
    -- Short-term 5-minute rolling momentum (2 features)
    me.box_touches_5m,
    me.shots_in_box_5m,
    -- Match-to-date running dominance (6 features)
    me.box_touches_cum / me.elapsed_mins AS box_touches_rate,
    (me.box_entries_cum - opp.box_entries_cum) / me.elapsed_mins AS box_entries_diff_rate,
    safe_share(me.poss_cum, opp.poss_cum) AS poss_share_cum,
    safe_share(me.passes_f3_acc_cum, opp.passes_f3_acc_cum) AS field_tilt_cum,
    me.avg_x_cum - opp.avg_x_cum AS avg_x_diff_cum,
    (opp.clearances_cum - me.clearances_cum) / me.elapsed_mins AS clearances_diff_rate,
    -- Live game state & clock (4 features)
    (
        (me.own_goals_for_cum + opp.own_goals_conceded_cum)
        - (opp.own_goals_for_cum + me.own_goals_conceded_cum)
    )::DOUBLE AS score_diff,
    (opp.red_cards_cum - me.red_cards_cum)::DOUBLE AS man_advantage,
    me.t::DOUBLE / 90.0 AS minute_norm,
    me.is_home,
    -- Pre-match ClubElo context (4 features; 0.0 when neutrally imputed)
    me.elo_diff,
    me.team_elo_norm,
    me.golo_diff,
    me.has_elo
FROM team_cum me
JOIN team_cum opp
    ON me.match_id = opp.match_id
   AND me.period_value = opp.period_value
   AND me.t = opp.t
   AND me.opp_team_id = opp.team_id
ORDER BY me.match_id, me.team_id, me.period_value, me.t
"""


# ---------------------------------------------------------------------------
# Data loading, panel construction, target labeling, and sequence slicing
# ---------------------------------------------------------------------------


def _has_all_per_match_tables(root: Path) -> bool:
    """Checks whether per-match events, team_stats, and metadata CSVs exist."""
    return (
        any(root.glob("match_*_events.csv"))
        and any(root.glob("match_*_team_stats.csv"))
        and any(root.glob("match_*_metadata.csv"))
    )


def _ensure_match_elo_table(con: duckdb.DuckDBPyConnection) -> None:
    """Create an empty ``match_elo`` table if callers registered only core match tables."""
    existing = {str(row[0]).lower() for row in con.execute("SHOW TABLES").fetchall()}
    if "match_elo" not in existing:
        con.execute(_CREATE_EMPTY_MATCH_ELO_SQL)


def load_match_tables(
    data_dir: Path | str = "output",
    use_all_matches: bool = True,
    elo_path: Path | str | None = None,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> duckdb.DuckDBPyConnection:
    """Load ``events``, ``team_stats``, ``metadata``, and optional ``match_elo`` CSVs into DuckDB.

    Prefers per-match ``match_*_*.csv`` files when ``use_all_matches`` is true, falling back to
    ``combined/``. Missing or empty ``match_elo.csv`` registers an empty table (neutral ``0.0``).
    """
    root = Path(data_dir)
    con = duckdb.connect()
    elo_file = Path(elo_path) if elo_path is not None else root / "match_elo.csv"

    def _register_elo(active_progress: Progress | None, task_id: object) -> None:
        if active_progress is not None and task_id is not None:
            active_progress.update(task_id, status="match_elo")  # type: ignore[arg-type]
        if elo_file.exists() and elo_file.stat().st_size > 0:
            con.execute(_CREATE_MATCH_ELO_FROM_CSV_SQL, [str(elo_file)])
            logger.debug("Loaded DuckDB table 'match_elo' from %s", elo_file)
        else:
            con.execute(_CREATE_EMPTY_MATCH_ELO_SQL)
            logger.debug("Registered empty DuckDB table 'match_elo' (missing or empty)")
        if active_progress is not None and task_id is not None:
            active_progress.advance(task_id, 1)  # type: ignore[arg-type]

    use_per_match = use_all_matches and _has_all_per_match_tables(root)
    if not use_per_match:
        combined_dir = root / "combined"
        for table_name in _CREATE_TABLE_SQL:
            csv_path = combined_dir / f"combined_{table_name}.csv"
            if not csv_path.exists():
                con.close()
                raise FileNotFoundError(
                    f"Missing '{csv_path}'. Run `python -m src.main` first or pass a valid "
                    "`data_dir`.",
                )

    total_tables = len(_CREATE_TABLE_SQL) + 1
    with _maybe_progress(progress, show_progress) as active_progress:
        task_id = (
            active_progress.add_task(
                "Loading DuckDB tables",
                total=total_tables,
                status="",
            )
            if active_progress is not None
            else None
        )
        for table_name, create_sql in _CREATE_TABLE_SQL.items():
            if active_progress is not None and task_id is not None:
                active_progress.update(task_id, status=table_name)
            source = (
                root / f"match_*_{table_name}.csv"
                if use_per_match
                else root / "combined" / f"combined_{table_name}.csv"
            )
            con.execute(create_sql, [str(source)])
            logger.debug("Loaded DuckDB table '%s' from %s", table_name, source)
            if active_progress is not None and task_id is not None:
                active_progress.advance(task_id, 1)
        _register_elo(active_progress, task_id)
        if active_progress is not None and task_id is not None:
            active_progress.update(task_id, status="")

    return con


def add_future_goal_labels(
    panel: pd.DataFrame,
    horizon_minutes: int | None = None,
    high_xg_threshold: float | None = None,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> pd.DataFrame:
    """Add ``goal_next_m``, ``shot_in_box_next_m``, ``high_xg_next_m``, and ``has_full_horizon``.

    Labels look strictly ahead in ``(t, t + horizon_minutes]`` within the same half (never across
    halftime) and credit own goals to the benefiting team.
    """
    if horizon_minutes is None or high_xg_threshold is None:
        cfg = load_lstm_config()
        if horizon_minutes is None:
            horizon_minutes = cfg.horizon_minutes
        if high_xg_threshold is None:
            high_xg_threshold = cfg.high_xg_threshold
    if horizon_minutes < 1:
        raise ValueError(f"horizon_minutes must be >= 1, got {horizon_minutes}")

    sorted_panel = panel.sort_values(["match_id", "team_id", "period_value", "t"]).reset_index(
        drop=True,
    )
    goals = sorted_panel["goals_scored"].to_numpy(dtype=np.int32)
    shots = (
        sorted_panel["shots_in_box"].to_numpy(dtype=np.float32)
        if "shots_in_box" in sorted_panel.columns
        else np.zeros(len(sorted_panel), dtype=np.float32)
    )
    xg_vals = (
        sorted_panel["xg_proxy"].to_numpy(dtype=np.float32)
        if "xg_proxy" in sorted_panel.columns
        else np.zeros(len(sorted_panel), dtype=np.float32)
    )
    minutes = sorted_panel["t"].to_numpy(dtype=np.int32)

    goal_next_m = np.zeros(len(sorted_panel), dtype=np.int8)
    shot_in_box_next_m = np.zeros(len(sorted_panel), dtype=np.int8)
    high_xg_next_m = np.zeros(len(sorted_panel), dtype=np.int8)
    has_full_horizon = np.zeros(len(sorted_panel), dtype=bool)

    grouped = sorted_panel.groupby(["match_id", "team_id", "period_value"], sort=False).groups
    n_groups = len(grouped)
    with _maybe_progress(progress, show_progress) as active_progress:
        task_id = (
            active_progress.add_task(
                "Labeling future targets",
                total=n_groups,
                status="",
            )
            if active_progress is not None
            else None
        )
        pending = 0
        for idx in grouped.values():
            half_pos = np.asarray(list(idx), dtype=np.int64)
            half_goals = goals[half_pos]
            half_shots = shots[half_pos]
            half_xg = xg_vals[half_pos]
            half_t = minutes[half_pos]
            half_max_t = int(half_t[-1])

            for local_i in range(len(half_pos)):
                win_end = local_i + 1 + horizon_minutes
                future_goals = half_goals[local_i + 1 : win_end]
                future_shots = half_shots[local_i + 1 : win_end]
                future_xg = half_xg[local_i + 1 : win_end]

                pos_idx = half_pos[local_i]
                goal_next_m[pos_idx] = 1 if np.any(future_goals > 0) else 0
                shot_in_box_next_m[pos_idx] = 1 if np.any(future_shots > 0) else 0
                high_xg_next_m[pos_idx] = 1 if float(np.sum(future_xg)) >= high_xg_threshold else 0
                has_full_horizon[pos_idx] = int(half_t[local_i]) + horizon_minutes <= half_max_t

            pending += 1
            if (
                active_progress is not None
                and task_id is not None
                and pending >= _PROGRESS_BATCH_SIZE
            ):
                active_progress.advance(task_id, pending)
                pending = 0
        if active_progress is not None and task_id is not None and pending > 0:
            active_progress.advance(task_id, pending)

    sorted_panel["goal_next_m"] = goal_next_m
    sorted_panel["shot_in_box_next_m"] = shot_in_box_next_m
    sorted_panel["high_xg_next_m"] = high_xg_next_m
    sorted_panel["has_full_horizon"] = has_full_horizon
    return sorted_panel


def build_minute_panel(
    con: duckdb.DuckDBPyConnection,
    horizon_minutes: int | None = None,
    high_xg_threshold: float | None = None,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> pd.DataFrame:
    """Build the minute-by-minute causal feature panel and future-goal labels from DuckDB."""
    if horizon_minutes is None:
        horizon_minutes = load_lstm_config().horizon_minutes
    if horizon_minutes < 1:
        raise ValueError(f"horizon_minutes must be >= 1, got {horizon_minutes}")

    _ensure_match_elo_table(con)
    with _maybe_progress(progress, show_progress) as active_progress:
        if active_progress is not None:
            with progress_task(active_progress, "Building minute panel (SQL)"):
                con.execute(_PANEL_MACROS_SQL)
                panel = con.execute(_PANEL_SQL).fetchdf()
        else:
            con.execute(_PANEL_MACROS_SQL)
            panel = con.execute(_PANEL_SQL).fetchdf()
        return add_future_goal_labels(
            panel,
            horizon_minutes=horizon_minutes,
            high_xg_threshold=high_xg_threshold,
            progress=active_progress,
        )


def build_minute_panel_from_frames(
    events_df: pd.DataFrame,
    team_stats_df: pd.DataFrame,
    metadata_df: pd.DataFrame,
    horizon_minutes: int | None = None,
    high_xg_threshold: float | None = None,
    match_elo_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the causal minute panel from in-memory DataFrames (``match_elo_df`` is optional)."""
    con = duckdb.connect()
    try:
        con.register("events", events_df)
        con.register("team_stats", team_stats_df)
        con.register("metadata", metadata_df)
        if match_elo_df is not None:
            con.register("match_elo", match_elo_df)
        return build_minute_panel(
            con,
            horizon_minutes=horizon_minutes,
            high_xg_threshold=high_xg_threshold,
        )
    finally:
        con.close()


def _extract_half_sequences(
    half_features: np.ndarray,
    half_targets: np.ndarray,
    half_minutes: np.ndarray,
    half_valid: np.ndarray,
    half_positions: np.ndarray,
    sequence_length: int,
    half_aux: np.ndarray | None = None,
) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[int]]:
    """Extracts contiguous ``sequence_length`` windows within a single half."""
    seq_x: list[np.ndarray] = []
    seq_y: list[float] = []
    seq_aux: list[np.ndarray] = []
    meta_rows: list[int] = []

    span = sequence_length - 1
    for i in range(span, len(half_positions)):
        if not half_valid[i]:
            continue
        # Guard against missing minutes inside a half.
        if int(half_minutes[i]) - int(half_minutes[i - span]) != span:
            continue
        seq_x.append(half_features[i - span : i + 1])
        seq_y.append(float(half_targets[i]))
        if half_aux is not None:
            seq_aux.append(half_aux[i])
        meta_rows.append(int(half_positions[i]))

    return seq_x, seq_y, seq_aux, meta_rows


def _build_sequences_core(
    panel: pd.DataFrame,
    sequence_length: int,
    feature_names: Sequence[str],
    aux_target_names: Sequence[str] | None,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, pd.DataFrame]:
    """Shared half-bounded sequence extractor for single-task and multi-task pipelines."""
    if sequence_length < 1:
        raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")

    sorted_panel = panel.sort_values(["match_id", "team_id", "period_value", "t"]).reset_index(
        drop=True,
    )
    feature_matrix = sorted_panel[list(feature_names)].to_numpy(dtype=np.float32)
    targets = sorted_panel["goal_next_m"].to_numpy(dtype=np.float32)
    aux_cols = list(aux_target_names) if aux_target_names else []
    aux_matrix = sorted_panel[aux_cols].to_numpy(dtype=np.float32) if aux_cols else None
    minutes = sorted_panel["t"].to_numpy(dtype=np.int32)
    valid = sorted_panel["has_full_horizon"].to_numpy(dtype=bool)

    all_x: list[np.ndarray] = []
    all_y: list[float] = []
    all_aux: list[np.ndarray] = []
    meta_indices: list[int] = []

    grouped = sorted_panel.groupby(["match_id", "team_id", "period_value"], sort=False).groups
    with _maybe_progress(progress, show_progress) as active_progress:
        task_id = (
            active_progress.add_task(
                "Building half-bounded sequences",
                total=len(grouped),
                status="",
            )
            if active_progress is not None
            else None
        )
        pending = 0
        for idx in grouped.values():
            pos = np.asarray(list(idx), dtype=np.int64)
            hx, hy, ha, hm = _extract_half_sequences(
                feature_matrix[pos],
                targets[pos],
                minutes[pos],
                valid[pos],
                pos,
                sequence_length,
                half_aux=aux_matrix[pos] if aux_matrix is not None else None,
            )
            all_x.extend(hx)
            all_y.extend(hy)
            all_aux.extend(ha)
            meta_indices.extend(hm)
            pending += 1
            if (
                active_progress is not None
                and task_id is not None
                and pending >= _PROGRESS_BATCH_SIZE
            ):
                active_progress.advance(task_id, pending)
                pending = 0
        if active_progress is not None and task_id is not None and pending > 0:
            active_progress.advance(task_id, pending)

    if not all_x:
        empty_x = np.empty((0, sequence_length, len(feature_names)), dtype=np.float32)
        empty_y = np.empty((0,), dtype=np.float32)
        empty_aux = np.empty((0, len(aux_cols)), dtype=np.float32) if aux_cols else None
        empty_meta = sorted_panel.iloc[0:0].rename(columns={"t": "minute"})[list(META_COLUMNS)]
        return empty_x, empty_y, empty_aux, empty_meta

    x_arr = np.stack(all_x, axis=0).astype(np.float32)
    y_arr = np.asarray(all_y, dtype=np.float32)
    y_aux_arr = np.stack(all_aux, axis=0).astype(np.float32) if aux_cols else None
    meta_df = (
        sorted_panel.iloc[meta_indices]
        .rename(columns={"t": "minute"})[list(META_COLUMNS)]
        .reset_index(drop=True)
    )
    return x_arr, y_arr, y_aux_arr, meta_df


def build_sequences(
    panel: pd.DataFrame,
    sequence_length: int | None = None,
    feature_names: Sequence[str] = FEATURE_NAMES,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Slice a minute panel into ``(x, y, meta)`` sequences of length ``L`` strictly within halves.

    Sample ``i`` spans ``[t - L + 1 .. t]`` and predicts ``goal_next_m`` in ``(t, t + M]``.
    """
    seq_len = load_lstm_config().sequence_length if sequence_length is None else sequence_length
    x_arr, y_arr, _, meta_df = _build_sequences_core(
        panel=panel,
        sequence_length=seq_len,
        feature_names=feature_names,
        aux_target_names=None,
        show_progress=show_progress,
        progress=progress,
    )
    return x_arr, y_arr, meta_df


def build_sequences_with_aux(
    panel: pd.DataFrame,
    sequence_length: int | None = None,
    feature_names: Sequence[str] = FEATURE_NAMES,
    aux_target_names: Sequence[str] = AUX_TARGET_NAMES,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Slice a minute panel into ``(x, y, y_aux, meta)`` sequences with primary and aux targets."""
    seq_len = load_lstm_config().sequence_length if sequence_length is None else sequence_length
    x_arr, y_arr, y_aux_arr, meta_df = _build_sequences_core(
        panel=panel,
        sequence_length=seq_len,
        feature_names=feature_names,
        aux_target_names=aux_target_names,
        show_progress=show_progress,
        progress=progress,
    )
    if y_aux_arr is None:
        y_aux_arr = np.empty((len(y_arr), 0), dtype=np.float32)
    return x_arr, y_arr, y_aux_arr, meta_df


def _split_match_ids(
    unique_matches: np.ndarray,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> tuple[set[int], set[int], set[int]]:
    """Randomly partitions unique ``match_id`` values into train, val, and test sets."""
    n_matches = len(unique_matches)
    if n_matches < 3:
        raise ValueError(f"Need at least 3 matches to split train/val/test, got {n_matches}")
    if val_ratio < 0.0 or test_ratio < 0.0 or (val_ratio + test_ratio) >= 1.0:
        raise ValueError("val_ratio and test_ratio must be >= 0 and sum to < 1.0")

    shuffled = unique_matches.copy()
    np.random.default_rng(seed).shuffle(shuffled)

    n_test = max(1, round(n_matches * test_ratio)) if test_ratio > 0 else 0
    n_val = max(1, round(n_matches * val_ratio)) if val_ratio > 0 else 0
    if n_test + n_val >= n_matches:
        n_test = 1 if test_ratio > 0 else 0
        n_val = 1 if val_ratio > 0 else 0

    test_ids = {int(mid) for mid in shuffled[:n_test]}
    val_ids = {int(mid) for mid in shuffled[n_test : n_test + n_val]}
    train_ids = {int(mid) for mid in shuffled[n_test + n_val :]}
    return train_ids, val_ids, test_ids


def _scale_features(
    x_arr: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    clip_z: float,
) -> np.ndarray:
    """Applies z-score standardization, replaces non-finite values with 0, and clips."""
    scaled = (x_arr - mean) / std
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(scaled, -clip_z, clip_z).astype(np.float32)


def split_and_scale(
    x: np.ndarray,
    y: np.ndarray,
    meta: pd.DataFrame,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    seed: int | None = None,
    clip_z: float = 5.0,
    y_aux: np.ndarray | None = None,
    aux_target_names: Sequence[str] = (),
) -> LSTMDatasetBundle:
    """Split sequences by ``match_id`` and z-score standardize using train-split statistics only."""
    if val_ratio is None or test_ratio is None or seed is None:
        cfg = load_lstm_config()
        if val_ratio is None:
            val_ratio = cfg.val_ratio
        if test_ratio is None:
            test_ratio = cfg.test_ratio
        if seed is None:
            seed = cfg.seed

    unique_matches = np.sort(meta["match_id"].unique())
    train_ids, val_ids, test_ids = _split_match_ids(unique_matches, val_ratio, test_ratio, seed)

    match_col = meta["match_id"].to_numpy(dtype=np.int64)
    train_mask = np.isin(match_col, list(train_ids))
    val_mask = np.isin(match_col, list(val_ids))
    test_mask = np.isin(match_col, list(test_ids))

    x_train_raw = x[train_mask]
    mean = np.nanmean(x_train_raw, axis=(0, 1))
    mean = np.where(np.isfinite(mean), mean, 0.0).astype(np.float32)

    std = np.nanstd(x_train_raw, axis=(0, 1))
    std = np.where((std > 1e-8) & np.isfinite(std), std, 1.0).astype(np.float32)

    def _split(mask: np.ndarray) -> SequenceSplit:
        return SequenceSplit(
            x=_scale_features(x[mask], mean, std, clip_z),
            y=y[mask].astype(np.float32),
            meta=meta.loc[mask].reset_index(drop=True),
            y_aux=y_aux[mask].astype(np.float32) if y_aux is not None else None,
        )

    seq_len = int(x.shape[1]) if x.ndim == 3 else 0
    return LSTMDatasetBundle(
        train=_split(train_mask),
        val=_split(val_mask),
        test=_split(test_mask),
        feature_names=FEATURE_NAMES,
        feature_mean=mean,
        feature_std=std,
        sequence_length=seq_len,
        horizon_minutes=0,
        aux_target_names=tuple(aux_target_names) if y_aux is not None else (),
        val_ratio=float(val_ratio),
        test_ratio=float(test_ratio),
        seed=int(seed),
    )


def count_source_matches(
    data_dir: Path | str | None = None,
    use_all_matches: bool | None = None,
) -> int:
    """Return the number of distinct source matches under ``data_dir``."""
    if data_dir is None or use_all_matches is None:
        cfg = load_lstm_config()
        if data_dir is None:
            data_dir = resolve_project_path(cfg.data_dir)
        if use_all_matches is None:
            use_all_matches = cfg.use_all_matches

    root = Path(data_dir)
    if use_all_matches and _has_all_per_match_tables(root):
        return len(list(root.glob("match_*_metadata.csv")))

    combined_meta = root / "combined" / "combined_metadata.csv"
    if not combined_meta.exists():
        raise FileNotFoundError(
            f"Missing '{combined_meta}'. Run `python -m src.main` first or pass valid `data_dir`.",
        )
    return int(pd.read_csv(combined_meta, usecols=["match_id"])["match_id"].nunique())


def prepare_lstm_dataset(
    data_dir: Path | str | None = None,
    sequence_length: int | None = None,
    horizon_minutes: int | None = None,
    use_all_matches: bool | None = None,
    val_ratio: float | None = None,
    test_ratio: float | None = None,
    seed: int | None = None,
    high_xg_threshold: float | None = None,
    config: LSTMConfig | None = None,
    elo_path: Path | str | None = None,
    *,
    show_progress: bool = True,
) -> LSTMDatasetBundle:
    """Run the end-to-end pipeline: load CSVs, build panel & sequences, split by match, and scale.

    When ``elo_path`` is omitted, uses ``cfg.elo_path`` if ``data_dir`` is also omitted, else
    ``<data_dir>/match_elo.csv``.
    """
    ensure_logging()
    cfg = config or load_lstm_config()
    resolved_data_dir = (
        Path(data_dir) if data_dir is not None else resolve_project_path(cfg.data_dir)
    )
    if elo_path is not None:
        resolved_elo_path = Path(elo_path)
    elif data_dir is None:
        resolved_elo_path = resolve_project_path(cfg.elo_path)
    else:
        resolved_elo_path = resolved_data_dir / "match_elo.csv"

    seq_len = cfg.sequence_length if sequence_length is None else sequence_length
    horizon = cfg.horizon_minutes if horizon_minutes is None else horizon_minutes
    all_matches = cfg.use_all_matches if use_all_matches is None else use_all_matches
    val_r = cfg.val_ratio if val_ratio is None else val_ratio
    test_r = cfg.test_ratio if test_ratio is None else test_ratio
    split_seed = cfg.seed if seed is None else seed
    xg_thresh = cfg.high_xg_threshold if high_xg_threshold is None else high_xg_threshold

    with create_progress(disable=not show_progress) as progress:
        con = load_match_tables(
            data_dir=resolved_data_dir,
            use_all_matches=all_matches,
            elo_path=resolved_elo_path,
            progress=progress,
        )
        try:
            panel = build_minute_panel(
                con,
                horizon_minutes=horizon,
                high_xg_threshold=xg_thresh,
                progress=progress,
            )
        finally:
            con.close()

        x, y, y_aux, meta = build_sequences_with_aux(
            panel,
            sequence_length=seq_len,
            feature_names=FEATURE_NAMES,
            aux_target_names=AUX_TARGET_NAMES,
            progress=progress,
        )
        with progress_task(progress, "Splitting & scaling sequences"):
            bundle = split_and_scale(
                x=x,
                y=y,
                meta=meta,
                val_ratio=val_r,
                test_ratio=test_r,
                seed=split_seed,
                y_aux=y_aux,
                aux_target_names=AUX_TARGET_NAMES,
            )
    bundle.horizon_minutes = horizon
    bundle.high_xg_threshold = float(xg_thresh)
    bundle.num_source_matches = count_source_matches(
        data_dir=resolved_data_dir,
        use_all_matches=all_matches,
    )
    return bundle


_STRING_META_COLS = frozenset({"team_name", "opp_team_name"})


def _pack_split(prefix: str, split: SequenceSplit) -> dict[str, np.ndarray]:
    """Serializes one ``SequenceSplit`` into pickle-free NumPy arrays for ``.npz`` export."""
    payload: dict[str, np.ndarray] = {
        f"{prefix}_x": split.x.astype(np.float32),
        f"{prefix}_y": split.y.astype(np.float32),
    }
    if split.y_aux is not None:
        payload[f"{prefix}_y_aux"] = split.y_aux.astype(np.float32)
    for col in META_COLUMNS:
        key = f"{prefix}_meta_{col}"
        if col in _STRING_META_COLS:
            # Convert via list[str] so NumPy always stores fixed-width Unicode (<U...), not object.
            values = [str(val) for val in split.meta[col].fillna("")]
            payload[key] = np.asarray(values, dtype=str)
        else:
            payload[key] = split.meta[col].to_numpy()
    return payload


def _unpack_split(data: Mapping[str, np.ndarray], prefix: str) -> SequenceSplit:
    """Reconstructs a ``SequenceSplit`` from arrays loaded out of a ``.npz`` archive."""
    meta_dict: dict[str, object] = {}
    for col in META_COLUMNS:
        arr = data[f"{prefix}_meta_{col}"]
        if col in _STRING_META_COLS:
            meta_dict[col] = [str(val) for val in arr.tolist()]
        else:
            meta_dict[col] = arr
    y_aux_key = f"{prefix}_y_aux"
    y_aux = data[y_aux_key].astype(np.float32) if y_aux_key in data.files else None
    return SequenceSplit(
        x=data[f"{prefix}_x"].astype(np.float32),
        y=data[f"{prefix}_y"].astype(np.float32),
        meta=pd.DataFrame(meta_dict, columns=list(META_COLUMNS)),
        y_aux=y_aux,
    )


def save_dataset_bundle(
    bundle: LSTMDatasetBundle,
    path: Path | str,
    *,
    show_progress: bool = False,
    progress: Progress | None = None,
) -> Path:
    """Save an ``LSTMDatasetBundle`` to compressed ``.npz`` (fixed-width Unicode, no pickle)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def _pack_and_write() -> None:
        payload: dict[str, np.ndarray] = {
            "feature_names": np.asarray([str(name) for name in bundle.feature_names], dtype=str),
            "feature_mean": bundle.feature_mean.astype(np.float32),
            "feature_std": bundle.feature_std.astype(np.float32),
            "sequence_length": np.asarray(bundle.sequence_length, dtype=np.int64),
            "horizon_minutes": np.asarray(bundle.horizon_minutes, dtype=np.int64),
            "aux_target_names": np.asarray(
                [str(name) for name in bundle.aux_target_names],
                dtype=str,
            ),
        }
        if bundle.val_ratio is not None:
            payload["val_ratio"] = np.asarray(bundle.val_ratio, dtype=np.float64)
        if bundle.test_ratio is not None:
            payload["test_ratio"] = np.asarray(bundle.test_ratio, dtype=np.float64)
        if bundle.seed is not None:
            payload["seed"] = np.asarray(bundle.seed, dtype=np.int64)
        if bundle.num_source_matches is not None:
            payload["num_source_matches"] = np.asarray(bundle.num_source_matches, dtype=np.int64)
        if bundle.high_xg_threshold is not None:
            payload["high_xg_threshold"] = np.asarray(bundle.high_xg_threshold, dtype=np.float64)
        for prefix, split in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
            payload.update(_pack_split(prefix, split))

        np.savez_compressed(out_path, **payload)

    with _maybe_progress(progress, show_progress) as active_progress:
        if active_progress is not None:
            with progress_task(active_progress, f"Saving dataset ({out_path.name})"):
                _pack_and_write()
        else:
            _pack_and_write()
    return out_path


def load_dataset_bundle(path: Path | str) -> LSTMDatasetBundle:
    """Load an ``LSTMDatasetBundle`` from ``.npz`` with ``allow_pickle=False``."""
    with np.load(Path(path), allow_pickle=False) as data:
        aux_names = (
            tuple(str(name) for name in data["aux_target_names"].tolist())
            if "aux_target_names" in data.files
            else ()
        )
        return LSTMDatasetBundle(
            train=_unpack_split(data, "train"),
            val=_unpack_split(data, "val"),
            test=_unpack_split(data, "test"),
            feature_names=tuple(str(name) for name in data["feature_names"].tolist()),
            feature_mean=data["feature_mean"].astype(np.float32),
            feature_std=data["feature_std"].astype(np.float32),
            sequence_length=int(data["sequence_length"]),
            horizon_minutes=int(data["horizon_minutes"]),
            aux_target_names=aux_names,
            val_ratio=float(data["val_ratio"]) if "val_ratio" in data.files else None,
            test_ratio=float(data["test_ratio"]) if "test_ratio" in data.files else None,
            seed=int(data["seed"]) if "seed" in data.files else None,
            num_source_matches=(
                int(data["num_source_matches"]) if "num_source_matches" in data.files else None
            ),
            high_xg_threshold=(
                float(data["high_xg_threshold"]) if "high_xg_threshold" in data.files else None
            ),
        )


def is_bundle_fresh(
    bundle: LSTMDatasetBundle,
    cfg: LSTMConfig,
    num_source_matches: int | None = None,
) -> tuple[bool, list[str]]:
    """Return ``(is_fresh, mismatch_reasons)`` comparing a cached bundle to ``cfg``."""
    reasons: list[str] = []
    if bundle.feature_names != FEATURE_NAMES:
        reasons.append(f"feature_names ({len(bundle.feature_names)} != {len(FEATURE_NAMES)})")
    if bundle.sequence_length != cfg.sequence_length:
        reasons.append(f"sequence_length ({bundle.sequence_length} != {cfg.sequence_length})")
    if bundle.horizon_minutes != cfg.horizon_minutes:
        reasons.append(f"horizon_minutes ({bundle.horizon_minutes} != {cfg.horizon_minutes})")
    if bundle.aux_target_names != AUX_TARGET_NAMES:
        reasons.append(f"aux_target_names ({bundle.aux_target_names} != {AUX_TARGET_NAMES})")
    if bundle.val_ratio is None or not math.isclose(
        bundle.val_ratio,
        cfg.val_ratio,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        reasons.append(f"val_ratio ({bundle.val_ratio} != {cfg.val_ratio})")
    if bundle.test_ratio is None or not math.isclose(
        bundle.test_ratio,
        cfg.test_ratio,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        reasons.append(f"test_ratio ({bundle.test_ratio} != {cfg.test_ratio})")
    if bundle.seed != cfg.seed:
        reasons.append(f"seed ({bundle.seed} != {cfg.seed})")
    if bundle.high_xg_threshold is None or not math.isclose(
        bundle.high_xg_threshold,
        cfg.high_xg_threshold,
        rel_tol=0.0,
        abs_tol=1e-6,
    ):
        reasons.append(
            f"high_xg_threshold ({bundle.high_xg_threshold} != {cfg.high_xg_threshold})",
        )
    if num_source_matches is not None and bundle.num_source_matches != num_source_matches:
        reasons.append(
            f"num_source_matches ({bundle.num_source_matches} != {num_source_matches})",
        )
    return not reasons, reasons


def load_or_build_dataset(
    config: LSTMConfig | Path | str | None = None,
    project_root: Path | None = None,
    force_rebuild: bool = False,
    *,
    show_progress: bool = True,
) -> LSTMDatasetBundle:
    """Load the cached ``.npz`` bundle if fresh against ``config``, else rebuild and save it."""
    ensure_logging()
    cfg = config if isinstance(config, LSTMConfig) else load_lstm_config(config)
    dataset_path = resolve_project_path(cfg.dataset_path, project_root)
    data_dir = resolve_project_path(cfg.data_dir, project_root)
    source_matches = count_source_matches(
        data_dir=data_dir,
        use_all_matches=cfg.use_all_matches,
    )

    if not force_rebuild and dataset_path.exists():
        try:
            cached = load_dataset_bundle(dataset_path)
        except (BadZipFile, EOFError, KeyError, OSError, ValueError) as exc:
            logger.warning("Failed to load '%s' (%s); rebuilding...", dataset_path, exc)
        else:
            fresh, reasons = is_bundle_fresh(cached, cfg, num_source_matches=source_matches)
            if fresh:
                logger.info(
                    "Loaded up-to-date bundle '%s' (matches=%d, val=%.2f, test=%.2f)",
                    dataset_path,
                    source_matches,
                    cfg.val_ratio,
                    cfg.test_ratio,
                )
                return cached
            logger.info(
                "Cached bundle '%s' is stale (%s); rebuilding...",
                dataset_path,
                ", ".join(reasons),
            )

    elo_path = resolve_project_path(cfg.elo_path, project_root)
    bundle = prepare_lstm_dataset(
        data_dir=data_dir,
        config=cfg,
        elo_path=elo_path,
        show_progress=show_progress,
    )
    save_dataset_bundle(bundle, dataset_path, show_progress=show_progress)
    logger.info(
        "Rebuilt and saved bundle '%s' (matches=%s, val=%.2f, test=%.2f)",
        dataset_path,
        bundle.num_source_matches,
        cfg.val_ratio,
        cfg.test_ratio,
    )
    return bundle


def _parse_cli_args() -> argparse.Namespace:
    """Parse CLI arguments for exporting a compressed ``.npz`` bundle."""
    cli = argparse.ArgumentParser(description="Build and save a compressed LSTM dataset (.npz).")
    cli.add_argument("--config", help="Config file path (default: config/lstm_config.yaml).")
    cli.add_argument("--data-dir", help="Input directory with match_*_*.csv or combined/.")
    cli.add_argument("--output", help="Output .npz archive path (defaults to config).")
    cli.add_argument("--sequence-length", type=int, help="Past minutes L per sequence.")
    cli.add_argument("--horizon", type=int, help="Future prediction horizon M in minutes.")
    cli.add_argument("--val-ratio", type=float, help="Validation match split fraction.")
    cli.add_argument("--test-ratio", type=float, help="Test match split fraction.")
    cli.add_argument("--combined-only", action="store_true", help="Use combined/ CSVs only.")
    cli.add_argument("--seed", type=int, help="Random seed for match-level split.")
    add_logging_args(cli)
    return cli.parse_args()


def main() -> None:
    """CLI entry point for building and exporting ``lstm_dataset.npz``."""
    args = _parse_cli_args()
    setup_logging(verbose=args.verbose, quiet=args.quiet)
    show_progress = not args.quiet
    cfg = load_lstm_config(args.config)
    bundle = prepare_lstm_dataset(
        data_dir=args.data_dir,
        sequence_length=args.sequence_length,
        horizon_minutes=args.horizon,
        use_all_matches=False if args.combined_only else cfg.use_all_matches,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
        config=cfg,
        elo_path=resolve_project_path(cfg.elo_path) if args.data_dir is None else None,
        show_progress=show_progress,
    )
    output_target = (
        Path(args.output) if args.output is not None else resolve_project_path(cfg.dataset_path)
    )
    out_path = save_dataset_bundle(bundle, output_target, show_progress=show_progress)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    logger.info(
        "Saved LSTM dataset bundle to: %s (%.2f MB) [val=%.2f, test=%.2f, seed=%s]",
        out_path.resolve(),
        size_mb,
        bundle.val_ratio,
        bundle.test_ratio,
        bundle.seed,
    )
    for name, split in (("train", bundle.train), ("val", bundle.val), ("test", bundle.test)):
        aux_str = ""
        if split.y_aux is not None and len(bundle.aux_target_names) == split.y_aux.shape[1]:
            rates = ", ".join(
                f"{col}={split.y_aux[:, i].mean():.2%}"
                for i, col in enumerate(bundle.aux_target_names)
            )
            aux_str = f", aux=({rates})"
        logger.info(
            "  %-5s: x=%s, y=%s, matches=%d, goal_rate=%.3f%%%s",
            name,
            split.x.shape,
            split.y.shape,
            split.meta["match_id"].nunique(),
            split.y.mean() * 100.0,
            aux_str,
        )


__all__ = [
    "AUX_TARGET_NAMES",
    "FEATURE_DESCRIPTIONS",
    "FEATURE_NAMES",
    "HIGH_XG_THRESHOLD",
    "META_COLUMNS",
    "LSTMDatasetBundle",
    "SequenceSplit",
    "add_future_goal_labels",
    "build_minute_panel",
    "build_minute_panel_from_frames",
    "build_sequences",
    "build_sequences_with_aux",
    "count_source_matches",
    "is_bundle_fresh",
    "load_dataset_bundle",
    "load_match_tables",
    "load_or_build_dataset",
    "prepare_lstm_dataset",
    "save_dataset_bundle",
    "split_and_scale",
]


if __name__ == "__main__":
    main()

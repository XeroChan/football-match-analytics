"""Graph datasets for the pass-network notebooks.

Turns the exported CSV tables (`output/`) into the `.npz` files read by
`04_graphs`, `05_gat` and `06_gat_events`:

* :func:`build_minute_graphs`  -> ``graphs.npz``          (one snapshot per minute)
* :func:`build_event_graphs`   -> ``graphs_events.npz``   (one snapshot per event)
* :func:`build_event_dataset`  -> ``dataset_events.npz``  (samples, labels, split)

Every graph has 23 nodes (11 home slots, 11 away slots, ball), 11 node features
and two 23x23 edge channels: completed passes (``A``) and lost passes (``A_loss``).
"""

from __future__ import annotations

import bisect
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from rich.progress import Progress

from src.logging_utils import create_progress, ensure_logging, progress_task

logger = logging.getLogger(__name__)

PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0  # metres
PASS_WINDOW = 5.0  # minutes of passes kept as edges
MAX_STALENESS = 10.0  # minutes until "position age" saturates
NODES = 23
N_FEATURES = 11
PASS, LOSS = 0, 1

EVENT_COLUMNS = [
    "match_id",
    "event_index",
    "expanded_minute",
    "second",
    "period_value",
    "team_id",
    "team_side",
    "player_id",
    "event_type",
    "outcome_type",
    "is_goal",
    "x",
    "y",
    "receiver_id",
    "next_player_id",
]
# penalties and out-of-play bookkeeping
SKIPPED_PERIODS = (5, 14, 16)


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def load_tables(
    out_dir: str | Path = "output",
    *,
    progress: Progress | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load events, formations and players tables for every match."""
    out = Path(out_dir)
    if progress is not None:
        with progress_task(progress, "Loading combined_events.csv"):
            events = pd.read_csv(out / "combined" / "combined_events.csv", usecols=EVENT_COLUMNS)
            events = events[~events["period_value"].isin(SKIPPED_PERIODS)].copy()
            events["czas"] = events["expanded_minute"] + events["second"].fillna(0) / 60
        formation_files = sorted(out.glob("*_formations.csv"))
        with progress_task(progress, "Loading formations CSVs", total=len(formation_files)) as tid:
            formation_frames = []
            for path in formation_files:
                formation_frames.append(pd.read_csv(path))
                progress.advance(tid, 1)
        formations = pd.concat(formation_frames, ignore_index=True)
        player_files = sorted(out.glob("*_players.csv"))
        with progress_task(progress, "Loading players CSVs", total=len(player_files)) as tid:
            player_frames = []
            for path in player_files:
                player_frames.append(pd.read_csv(path))
                progress.advance(tid, 1)
        players = pd.concat(player_frames, ignore_index=True)
        return events, formations, players

    events = pd.read_csv(out / "combined" / "combined_events.csv", usecols=EVENT_COLUMNS)
    events = events[~events["period_value"].isin(SKIPPED_PERIODS)].copy()
    events["czas"] = events["expanded_minute"] + events["second"].fillna(0) / 60
    formations = pd.concat(
        [pd.read_csv(f) for f in sorted(out.glob("*_formations.csv"))], ignore_index=True,
    )
    players = pd.concat(
        [pd.read_csv(f) for f in sorted(out.glob("*_players.csv"))], ignore_index=True,
    )
    return events, formations, players


def _winner_of(possession: str | None, home: str = "home") -> float:
    return float(possession == home)


# --------------------------------------------------------------------------- #
# minute-level graphs
# --------------------------------------------------------------------------- #
def _player_positions(events: pd.DataFrame, minutes: np.ndarray) -> pd.DataFrame:
    """Last known position of every player at every minute mark."""
    moves = events.dropna(subset=["player_id", "x", "y"])[["player_id", "czas", "x", "y"]]
    moves = moves.sort_values("czas")
    players = moves["player_id"].unique()
    grid = pd.DataFrame(
        {
            "player_id": np.repeat(players, len(minutes)),
            "minuta": np.tile(np.asarray(minutes, dtype=float), len(players)),
        },
    )
    merged = pd.merge_asof(
        grid.sort_values("minuta"),
        moves,
        left_on="minuta",
        right_on="czas",
        by="player_id",
        direction="backward",
    )
    merged["minuta"] = merged["minuta"].astype(int)
    merged["swiezosc"] = (merged["minuta"] - merged["czas"]).clip(upper=MAX_STALENESS)
    return merged.set_index(["player_id", "minuta"])


def _slot_tables(formations: pd.DataFrame, minutes: np.ndarray):
    """(side, slot) -> {minute: player_id} and {minute: (x, y) in metres}."""
    rows_all = formations[formations["slot_number"].between(1, 11)]
    rows_all = rows_all[rows_all["end_minute_expanded"] > rows_all["start_minute_expanded"]]

    players_at, pitch_at = {}, {}
    for (side, slot), rows in rows_all.groupby(["team_side", "slot_number"]):
        rows = rows.sort_values("start_minute_expanded")
        who, where = {}, {}
        for _, row in rows.iterrows():
            start = int(np.floor(row["start_minute_expanded"]))
            end = int(np.ceil(row["end_minute_expanded"]))
            for minute in minutes:
                if start <= minute < end:
                    who[minute] = row["player_id"]
                    # along the pitch
                    x = row["vertical"] * 10
                    # across the pitch
                    y = row["horizontal"] * 10
                    if side == "away":  # mirror to a common frame
                        x, y = 100 - x, 100 - y
                    where[minute] = (x * PITCH_LENGTH / 100, y * PITCH_WIDTH / 100)
        players_at[(side, slot)] = who
        pitch_at[(side, slot)] = where
    return players_at, pitch_at


def _minute_graph(match_id, events, formations, players, minutes, window=PASS_WINDOW):
    """Build the 23-node graph for every minute mark of one match."""
    match_events = events[events["match_id"] == match_id]
    match_formations = formations[formations["match_id"] == match_id]
    if match_events.empty or match_formations.empty:
        return None

    match_players = players[players["match_id"] == match_id]
    roles = dict(zip(match_players["player_id"], match_players["position"].fillna("")))
    is_keeper = {k: (v == "GK") for k, v in roles.items()}
    is_defender = {k: str(v).startswith("D") for k, v in roles.items()}

    positions = _player_positions(match_events, minutes)
    players_at, pitch_at = _slot_tables(match_formations, minutes)

    located = match_events.dropna(subset=["x", "y"]).sort_values("czas")
    ball = pd.merge_asof(
        pd.DataFrame({"minuta": np.asarray(minutes, dtype=float)}),
        located[["czas", "x", "y", "player_id", "team_side", "period_value"]],
        left_on="minuta",
        right_on="czas",
        direction="backward",
    )

    possession = ball["team_side"].to_numpy(object)
    flips = match_events.sort_values("czas")
    flips = flips[flips["team_side"] != flips["team_side"].shift()]["czas"].to_numpy()
    since_flip = np.zeros(len(minutes), dtype=np.float32)
    for i, minute in enumerate(minutes):
        k = np.searchsorted(flips, minute, side="right")
        since_flip[i] = min(2.0, minute - flips[k - 1]) if k > 0 else 2.0

    side_of = (
        match_events.dropna(subset=["player_id"])
        .groupby("player_id")["team_side"]
        .first()
        .to_dict()
    )
    passes = match_events[
        (match_events["event_type"] == "Pass") & match_events["player_id"].notna()
    ].copy()
    passes["receiver"] = passes["receiver_id"].fillna(passes["next_player_id"])
    passes["receiver_side"] = passes["receiver"].map(side_of)
    passes = passes[passes["receiver_side"].notna()]
    passes["completed"] = (passes["outcome_type"] == "Successful") & (
        passes["receiver_side"] == passes["team_side"]
    )

    n = len(minutes)
    x_out = np.zeros((n, NODES, N_FEATURES), dtype=np.float32)
    a_out = np.zeros((n, NODES, NODES), dtype=np.float32)
    a_loss = np.zeros((n, NODES, NODES), dtype=np.float32)
    meta = np.zeros((n, 3), dtype=np.int64)

    for i, minute in enumerate(minutes):
        on_pitch = []
        side_in_possession = possession[i] if i < len(possession) else None
        possession_age = 1.0 - since_flip[i] / 2.0

        for side, base in (("home", 0), ("away", 11)):
            for slot in range(1, 12):
                idx = base + slot - 1
                pid = players_at.get((side, slot), {}).get(minute)
                if pid is None:
                    continue
                on_pitch.append((idx, pid, side, slot))

                if (pid, minute) in positions.index:
                    row = positions.loc[(pid, minute)]
                    x_m, y_m = row["x"] * PITCH_LENGTH / 100, row["y"] * PITCH_WIDTH / 100
                    if side == "away":
                        x_m, y_m = PITCH_LENGTH - x_m, PITCH_WIDTH - y_m
                    staleness, from_event = row["swiezosc"], 1.0
                else:
                    x_m, y_m = pitch_at.get((side, slot), {}).get(minute, (52.5, 34.0))
                    staleness, from_event = MAX_STALENESS, 0.0

                if pd.isna(x_m) or pd.isna(y_m) or pd.isna(staleness):
                    x_m, y_m = pitch_at.get((side, slot), {}).get(minute, (52.5, 34.0))
                    staleness, from_event = MAX_STALENESS, 0.0

                x_out[i, idx] = [
                    x_m / PITCH_LENGTH,
                    y_m / PITCH_WIDTH,
                    staleness / MAX_STALENESS,
                    float(side == "away"),
                    from_event,
                    float(is_keeper.get(pid, False)),
                    float(is_defender.get(pid, False)),
                    0.0,
                    0.0,
                    float(side_in_possession == side),
                    possession_age,
                ]

        current_ball = ball.iloc[i]
        has_ball = 0.0
        if pd.notna(current_ball["x"]):
            bx, by = float(current_ball["x"]), float(current_ball["y"])
            if current_ball["team_side"] == "away":
                bx, by = 100 - bx, 100 - by
            age = (
                min(MAX_STALENESS, max(0.0, minute - current_ball["czas"])) / MAX_STALENESS
                if pd.notna(current_ball["czas"])
                else 1.0
            )
            x_out[i, 22] = [
                bx / 100,
                by / 100,
                age,
                0.5,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                0.5,
                possession_age,
            ]
            has_ball = 1.0

        in_window = passes[(passes["czas"] > minute - window) & (passes["czas"] <= minute)]
        node_of = {pid: idx for idx, pid, _, _ in on_pitch}
        for _, row in in_window.iterrows():
            a = node_of.get(row["player_id"])
            b = node_of.get(row["receiver"])
            if a is not None and b is not None and a != b:
                (a_out if row["completed"] else a_loss)[i, a, b] += 1.0

        if has_ball and pd.notna(current_ball["player_id"]):
            holder = node_of.get(current_ball["player_id"])
            if holder is not None:
                a_out[i, 22, holder] = 1.0
                a_out[i, holder, 22] = 1.0
                x_out[i, holder, 8] = 1.0

        meta[i] = (
            match_id,
            int(current_ball["period_value"]) if pd.notna(current_ball["period_value"]) else 0,
            minute,
        )

    peak = a_out.max()
    if peak > 0:
        a_out = np.log1p(a_out) / np.log1p(peak)
    return x_out, a_out, a_loss, meta


def build_minute_graphs(
    out_dir: str | Path = "output",
    *,
    grid: int = 1,
    window: float = PASS_WINDOW,
    name: str = "graphs.npz",
    verbose: bool = True,
) -> Path:
    """Snapshot every minute of every match -> ``output/graphs.npz``."""
    ensure_logging()
    out = Path(out_dir)
    target = out / name
    log_fn = logger.info if verbose else logger.debug

    xs, graphs, losses, metas = [], [], [], []
    total_snapshots = 0
    with create_progress(disable=not verbose) as progress:
        events, formations, players = load_tables(out, progress=progress)
        matches = sorted(events["match_id"].unique())
        task_id = progress.add_task("Building minute graphs", total=len(matches), status="")
        for match_id in matches:
            match_events = events[events["match_id"] == match_id]
            last_minute = int(match_events["expanded_minute"].max())
            minutes = np.arange(1, last_minute + 1, grid)
            built = _minute_graph(match_id, match_events, formations, players, minutes, window)
            if built is not None:
                x_m, a_m, loss_m, meta_m = built
                xs.append(x_m)
                graphs.append(a_m)
                losses.append(loss_m)
                metas.append(meta_m)
                total_snapshots += len(meta_m)
            progress.update(task_id, status=f"{total_snapshots} snapshots")
            progress.advance(task_id, 1)
        progress.update(task_id, status="")

        with progress_task(progress, f"Saving {target.name}"):
            np.savez_compressed(
                target,
                X=np.concatenate(xs),
                A=np.concatenate(graphs),
                A_loss=np.concatenate(losses),
                meta=np.concatenate(metas),
            )

    log_fn(
        "Built minute graphs: matches=%d | snapshots=%d | saved=%s (%.1f MB)",
        len(xs),
        total_snapshots,
        target.name,
        target.stat().st_size / 1024**2,
    )
    return target


# --------------------------------------------------------------------------- #
# event-level graphs
# --------------------------------------------------------------------------- #
def _active(by_slot: dict, side: str, slot: int, minute: float):
    """Who fills a formation slot at a given minute.

    Past the last formation entry (stoppage time) the last known lineup stays,
    otherwise the nodes would be empty for the closing minutes of every match.
    """
    entry = by_slot.get((side, slot))
    if entry is None:
        return None
    starts, rows = entry
    k = bisect.bisect_right(starts, minute) - 1
    if k < 0:
        return None
    return rows[k]


def _slots(formations: pd.DataFrame, match_id) -> dict:
    rows = formations[
        (formations["match_id"] == match_id) & formations["slot_number"].between(1, 11)
    ].copy()
    rows = rows[rows["end_minute_expanded"] > rows["start_minute_expanded"]]
    rows = rows.sort_values("start_minute_expanded")
    by_slot = {}
    for (side, slot), group in rows.groupby(["team_side", "slot_number"]):
        by_slot[(side, int(slot))] = (
            group["start_minute_expanded"].to_numpy(),
            group.to_dict("records"),
        )
    return by_slot


def _event_match(match_id, events, formations, players, window=PASS_WINDOW, dense=False):
    """Build one match event by event (23 nodes, passes, turnovers, ball owner)."""
    match_events = events[events["match_id"] == match_id]
    match_events = match_events.sort_values(["period_value", "czas"]).reset_index(drop=True)
    by_slot = _slots(formations, match_id)

    side_of = (
        match_events.dropna(subset=["player_id"])
        .groupby("player_id")["team_side"]
        .first()
        .to_dict()
    )
    match_players = players[players["match_id"] == match_id]
    roles = dict(zip(match_players["player_id"], match_players["position"].fillna("")))
    is_keeper = {k: (v == "GK") for k, v in roles.items()}
    is_defender = {k: str(v).startswith("D") for k, v in roles.items()}

    def node_of(side, slot):
        return (0 if side == "home" else 11) + slot - 1

    def slot_of(player_id, side, minute):
        for slot in range(1, 12):
            row = _active(by_slot, side, slot, minute)
            if row is not None and row["player_id"] == player_id:
                return slot
        return None

    latest, edges = {}, []
    flips = [
        float(match_events.loc[k, "czas"])
        for k in range(1, len(match_events))
        if match_events.loc[k, "team_side"] != match_events.loc[k - 1, "team_side"]
    ]

    n = len(match_events)
    x_out = np.zeros((n, NODES, N_FEATURES), dtype=np.float32)
    meta = np.zeros((n, 3), dtype=np.float64)
    ball_owner = np.full(n, -1, dtype=np.int8)
    if dense:
        a_pass = np.zeros((n, NODES, NODES), dtype=np.float32)
        a_loss = np.zeros((n, NODES, NODES), dtype=np.float32)
        a_ball = np.zeros((n, NODES, NODES), dtype=np.float32)

    for i, row in match_events.iterrows():
        minute = float(row["czas"])
        pid = row["player_id"]

        if pd.notna(pid) and row["ma_poz"]:
            x_m, y_m = float(row["x"]) * PITCH_LENGTH / 100, float(row["y"]) * PITCH_WIDTH / 100
            if row["team_side"] == "away":
                x_m, y_m = PITCH_LENGTH - x_m, PITCH_WIDTH - y_m
            latest[pid] = (x_m, y_m, minute)

        in_possession = row["team_side"]
        k = bisect.bisect_right(flips, minute) - 1
        since_flip = min(2.0, max(0.0, minute - flips[k])) if k >= 0 else 2.0
        possession_age = 1.0 - since_flip / 2.0

        actor = -1
        for side in ("home", "away"):
            for slot in range(1, 12):
                idx = node_of(side, slot)
                current = _active(by_slot, side, slot, minute)
                if current is None:
                    continue
                slot_player = current["player_id"]
                if slot_player in latest:
                    px, py, seen = latest[slot_player]
                    # extra time can move the clock backwards, so staleness must not go negative
                    staleness, from_event = min(MAX_STALENESS, max(0.0, minute - seen)), 1.0
                else:
                    fx, fy = float(current["vertical"]) * 10, float(current["horizontal"]) * 10
                    if side == "away":
                        fx, fy = 100 - fx, 100 - fy
                    px, py = fx * PITCH_LENGTH / 100, fy * PITCH_WIDTH / 100
                    staleness, from_event = MAX_STALENESS, 0.0
                if pd.notna(pid) and slot_player == pid:
                    actor = idx
                x_out[i, idx] = [
                    px / PITCH_LENGTH,
                    py / PITCH_WIDTH,
                    staleness / MAX_STALENESS,
                    float(side == "away"),
                    from_event,
                    float(is_keeper.get(slot_player, False)),
                    float(is_defender.get(slot_player, False)),
                    0.0,
                    float(actor == idx),
                    float(in_possession == side),
                    possession_age,
                ]

        if row["ma_poz"]:
            bx, by = float(row["x"]), float(row["y"])
            if row["team_side"] == "away":
                bx, by = 100 - bx, 100 - by
            x_out[i, 22] = [
                bx / 100,
                by / 100,
                0.0,
                0.5,
                1.0,
                0.0,
                0.0,
                1.0,
                1.0,
                0.5,
                possession_age,
            ]
            ball_owner[i] = actor

        if row["event_type"] == "Pass" and pd.notna(pid):
            receiver = row["receiver_id"] if pd.notna(row["receiver_id"]) else row["next_player_id"]
            receiver_side = side_of.get(receiver)
            if pd.notna(receiver) and receiver_side is not None:
                from_slot = slot_of(pid, row["team_side"], minute)
                to_slot = slot_of(receiver, receiver_side, minute)
                if from_slot is not None and to_slot is not None:
                    a, b = node_of(row["team_side"], from_slot), node_of(receiver_side, to_slot)
                    if a != b:
                        completed = (row["outcome_type"] == "Successful") and (
                            receiver_side == row["team_side"]
                        )
                        edges.append((minute, i, a, b, PASS if completed else LOSS))

        if dense:
            for edge_minute, _, a, b, kind in edges:
                if edge_minute > minute - window:
                    (a_pass if kind == PASS else a_loss)[i, a, b] += 1.0
            if ball_owner[i] >= 0:
                holder = int(ball_owner[i])
                a_ball[i, 22, holder] = 1.0
                a_ball[i, holder, 22] = 1.0

        meta[i] = (match_id, float(row["period_value"]), minute)

    built = {"X": x_out, "meta": meta, "pilka_idx": ball_owner, "edges": edges}
    if dense:
        built.update(A_pass=a_pass, A_loss=a_loss, A_ball=a_ball)
    return built


def build_event_graphs(
    out_dir: str | Path = "output",
    *,
    match_ids=None,
    save: bool = True,
    window: float = PASS_WINDOW,
    name: str = "graphs_events.npz",
    verbose: bool = True,
):
    """Snapshot every event of every match -> ``output/graphs_events.npz``.

    With ``match_ids=[1729190]`` and ``save=False`` it returns the arrays for those
    matches instead of writing a file (used for the single-match comparison).
    """
    ensure_logging()
    out = Path(out_dir)
    log_fn = logger.info if verbose else logger.debug

    if not save:
        events, formations, players = load_tables(out)
        events["ma_poz"] = ~((events["x"] == 0) & (events["y"] == 0))
        matches = sorted(events["match_id"].unique()) if match_ids is None else list(match_ids)
        return [
            _event_match(mid, events, formations, players, window, dense=True) for mid in matches
        ]

    target = out / name
    xs, metas, owners, edges = [], [], [], []
    step_off, edge_off = [0], [0]
    with create_progress(disable=not verbose) as progress:
        events, formations, players = load_tables(out, progress=progress)
        events["ma_poz"] = ~((events["x"] == 0) & (events["y"] == 0))
        matches = sorted(events["match_id"].unique()) if match_ids is None else list(match_ids)
        task_id = progress.add_task("Building event graphs", total=len(matches), status="")
        for match_id in matches:
            built = _event_match(match_id, events, formations, players, window, dense=False)
            xs.append(built["X"])
            metas.append(built["meta"])
            owners.append(built["pilka_idx"])
            edges.extend(built["edges"])
            step_off.append(step_off[-1] + len(built["X"]))
            edge_off.append(len(edges))
            progress.update(
                task_id,
                status=f"steps={step_off[-1]} edges={edge_off[-1]}",
            )
            progress.advance(task_id, 1)
        progress.update(task_id, status="")

        with progress_task(progress, f"Saving {target.name}"):
            np.savez_compressed(
                target,
                X=np.concatenate(xs),
                meta=np.concatenate(metas),
                pilka_idx=np.concatenate(owners),
                krawedzie=np.array(edges, dtype=np.float32).reshape(-1, 5),
                kroki_off=np.array(step_off, dtype=np.int32),
                krawedzie_off=np.array(edge_off, dtype=np.int32),
                mecze=np.array(matches, dtype=np.int64),
            )

    log_fn(
        "Built event graphs: matches=%d | steps=%d | edges=%d | saved=%s (%.1f MB)",
        len(matches),
        step_off[-1],
        edge_off[-1],
        target.name,
        target.stat().st_size / 1024**2,
    )
    return target


# --------------------------------------------------------------------------- #
# event-level samples, labels and split
# --------------------------------------------------------------------------- #
def _goal_times(out_dir: Path) -> dict:
    """Goal times per (side, match); own goals credited to the other team."""
    events = pd.read_csv(
        Path(out_dir) / "combined" / "combined_events.csv",
        usecols=[
            "match_id",
            "team_side",
            "is_goal",
            "is_own_goal",
            "expanded_minute",
            "second",
            "period_value",
        ],
    )
    events = events[events["period_value"].isin([1, 2])]
    events["czas"] = events["expanded_minute"] + events["second"].fillna(0) / 60
    goals = events[events["is_goal"]].copy()
    goals["strona"] = np.where(
        goals["is_own_goal"],
        np.where(goals["team_side"] == "home", "away", "home"),
        goals["team_side"],
    )
    return {
        side: (goals[goals["strona"] == side].groupby("match_id")["czas"].apply(np.sort).to_dict())
        for side in ("home", "away")
    }


def _window_starts(meta: np.ndarray, step_offsets: np.ndarray, window: float = PASS_WINDOW):
    """First step inside the pass window of every step (same indexing as the edges)."""
    n = len(meta)
    first = np.zeros(n, dtype=np.int64)
    for m in range(len(step_offsets) - 1):
        start, end = step_offsets[m], step_offsets[m + 1]
        clock = meta[start:end, 2]
        first[start:end] = start + np.searchsorted(clock, clock - window, side="right")
    return first


def build_event_dataset(
    out_dir: str | Path = "output",
    *,
    k: int = 40,
    delta: int = 10,
    step: int = 5,
    test: float = 0.15,
    val: float = 0.15,
    seed: int = 42,
    name: str = "dataset_events.npz",
    verbose: bool = True,
) -> Path:
    """Samples (k events back), labels (goal within delta minutes) and a match split."""
    ensure_logging()
    out = Path(out_dir)
    target = out / name
    log_fn = logger.info if verbose else logger.debug

    with create_progress(disable=not verbose) as progress:
        with progress_task(progress, "Loading graphs_events.npz"):
            graphs = np.load(out / "graphs_events.npz")
            meta = graphs["meta"]
            step_offsets = graphs["kroki_off"]
            edges = graphs["krawedzie"]
            n = len(meta)
            goal_times = _goal_times(out)

        with progress_task(progress, "Computing labels and splits"):
            y_home = np.zeros(n, dtype=np.float32)
            y_away = np.zeros(n, dtype=np.float32)
            for side, labels in (("home", y_home), ("away", y_away)):
                for match_id, times in goal_times[side].items():
                    rows = meta[:, 0] == match_id
                    clock = meta[rows, 2]
                    labels[rows] = (
                        np.searchsorted(times, clock + delta, side="right")
                        > np.searchsorted(times, clock, side="right")
                    ).astype(np.float32)

            regular = np.isin(meta[:, 1], [1, 2])
            last_minute = np.zeros(n)
            local = np.zeros(n, dtype=np.int64)
            for m in range(len(step_offsets) - 1):
                start, end = step_offsets[m], step_offsets[m + 1]
                local[start:end] = np.arange(end - start)
                for half in (1, 2):
                    rows = meta[start:end, 1] == half
                    if rows.any():
                        last_minute[start:end][rows] = meta[start:end, 2][rows].max()
            full_window = meta[:, 2] + delta <= last_minute

            source_local = np.clip(local - (k - 1), 0, None)
            source_global = np.zeros(n, dtype=np.int64)
            for m in range(len(step_offsets) - 1):
                start, end = step_offsets[m], step_offsets[m + 1]
                source_global[start:end] = start + source_local[start:end]
            has_history = local >= k - 1
            same_half = meta[source_global, 1] == meta[:, 1]
            every = local % step == 0

            keep = regular & full_window & has_history & same_half & every
            idx = np.nonzero(keep)[0]

            match_ids = meta[idx, 0]
            rng = np.random.default_rng(seed)
            unique_matches = np.unique(match_ids)
            rng.shuffle(unique_matches)
            n_test = int(len(unique_matches) * test)
            n_val = int(len(unique_matches) * val)
            test_matches = set(unique_matches[:n_test].tolist())
            val_matches = set(unique_matches[n_test : n_test + n_val].tolist())
            mask_test = np.isin(match_ids, list(test_matches))
            mask_val = np.isin(match_ids, list(val_matches))
            mask_train = ~(mask_test | mask_val)

            window_start = _window_starts(meta, step_offsets)
            match_of_edge = np.repeat(
                np.arange(len(step_offsets) - 1),
                np.diff(graphs["krawedzie_off"]),
            )
            global_steps = edges[:, 1] + step_offsets[match_of_edge]
            edges_per_step = np.bincount(global_steps.astype(np.int64), minlength=n + 1)
            edge_off = np.zeros(n + 1, dtype=np.int64)
            edge_off[1:] = np.cumsum(edges_per_step[:n])

        with progress_task(progress, f"Saving {target.name}"):
            np.savez_compressed(
                target,
                idx=idx.astype(np.int32),
                y_home=y_home[idx],
                y_away=y_away[idx],
                mask_train=mask_train.astype(np.uint8),
                mask_val=mask_val.astype(np.uint8),
                mask_test=mask_test.astype(np.uint8),
                pocz_okna=window_start.astype(np.int32),
                edge_off_krok=edge_off.astype(np.int32),
                ustawienia=np.array([k, delta, step, PASS_WINDOW]),
            )

    n_train = len(unique_matches) - n_test - n_val
    log_fn(
        "Built event dataset: samples=%d | train=%d (%d matches) | val=%d (%d) | "
        "test=%d (%d) | saved=%s (%.1f MB)",
        len(idx),
        int(mask_train.sum()),
        n_train,
        int(mask_val.sum()),
        n_val,
        int(mask_test.sum()),
        n_test,
        target.name,
        target.stat().st_size / 1024**2,
    )
    return target

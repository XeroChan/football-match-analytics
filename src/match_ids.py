"""WhoScored match ID catalogue loader and CDP scraper CLI."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TypeIs

from src.logging_utils import (
    add_logging_args,
    create_progress,
    ensure_logging,
    setup_logging,
)

logger = logging.getLogger(__name__)

StageSpec = int | Sequence[int] | Mapping[str, int]

MATCH_IDS_PATH: Path = Path(__file__).resolve().parent.parent / "config" / "match_ids.json"
DEFAULT_CDP_URL: str = "http://127.0.0.1:9222"
DEFAULT_STAGES: dict[str, dict[str, StageSpec]] = {
    "Premier League (England)": {
        "2023/24": 22076,
        "2024/25": 23400,
        "2025/26": 24533,
        "2026/27": 25544,
    },
    "LaLiga (Spain)": {
        "2023/24": 22176,
        "2024/25": 23401,
        "2025/26": 24622,
        "2026/27": 25662,
    },
    "Serie A (Italy)": {
        "2023/24": 22143,
        "2024/25": 23490,
        "2025/26": 24500,
        "2026/27": 25518,
    },
    "Bundesliga (Germany)": {
        "2023/24": 22128,
        "2024/25": 23471,
        "2025/26": 24478,
        "2026/27": 25666,
    },
    "Champions League (Europe)": {
        "2023/24": [22490, 22489, 22492, 22491, 22493, 22496, 22495, 22494, 22686],
        "2024/25": [23663, 24083],
        "2025/26": [24796, 24797],
        "2026/27": [25800],
    },
    "Europa League (Europe)": {
        "2023/24": [22510, 22512, 22511, 22513, 22514, 22517, 22515, 22516, 22687],
        "2024/25": [23665, 24084],
        "2025/26": [24798, 24799],
        "2026/27": [25801],
    },
    "Ligue 1 (France)": {
        "2023/24": 22105,
        "2024/25": 23414,
        "2025/26": 24609,
        "2026/27": 25554,
    },
    "Championship (England)": {
        "2023/24": [23160, 22080],
        "2024/25": [24355, 23427],
        "2025/26": [25405, 24580],
        "2026/27": [25588],
    },
    "League 1 (England)": {
        "2023/24": [23161, 22081],
        "2024/25": [24356, 23428],
        "2025/26": [25406, 24581],
        "2026/27": [25589],
    },
    "League 2 (England)": {
        "2023/24": [23162, 22079],
        "2024/25": [24357, 23429],
        "2025/26": [25407, 24582],
        "2026/27": [25590],
    },
    "FA Cup (England)": {
        "2023/24": 22647,
        "2024/25": 23778,
        "2025/26": 24887,
        "2026/27": 26093,
    },
    "Major League Soccer (USA)": {
        "2023": [22666, 21622],
        "2024": [23794, 22796],
        "2025": [24891, 24001],
        "2026": [26132, 24960],
    },
    "Eredivisie (Netherlands)": {
        "2023/24": [23242, 22225],
        "2024/25": [24421, 23405],
        "2025/26": [25484, 24542],
        "2026/27": [25537],
    },
    "Liga Portugal (Portugal)": {
        "2023/24": 22254,
        "2024/25": 23494,
        "2025/26": 24568,
        "2026/27": 25672,
    },
    "Premiership (Scotland)": {
        "2023/24": [23124, 23125, 22235],
        "2024/25": [24295, 24296, 23451],
        "2025/26": [25335, 25336, 24550],
        "2026/27": [25545],
    },
    "Serie A (Brazil)": {
        "2023": 21743,
        "2024": 22961,
        "2025": 24121,
        "2026": 25039,
    },
    "Super Lig (Turkey)": {
        "2023/24": 22331,
        "2024/25": 23530,
        "2025/26": 24627,
        "2026/27": 25681,
    },
    "EFL Cup (England)": {
        "2023/24": 22177,
        "2024/25": 23430,
        "2025/26": 24600,
        "2026/27": 25591,
    },
    "Premier League (Russia)": {
        "2023/24": 22201,
        "2024/25": 23417,
        "2025/26": 24555,
        "2026/27": 25631,
    },
    "Jupiler League (Belgium)": {
        "2023/24": [23324, 23040, 23042, 23041, 22144],
        "2024/25": [24431, 24207, 24241, 24242, 23382],
        "2025/26": [25500, 25289, 25288, 25287, 24549],
        "2026/27": [25564],
    },
    "Bundesliga 2 (Germany)": {
        "2023/24": 22129,
        "2024/25": 23472,
        "2025/26": 24479,
        "2026/27": 25667,
    },
    "UEFA Nations League A (International)": {
        "2022/23": [21378, 20392, 20391, 20390, 20389],
        "2024/25": [23839, 22908, 22907, 22906, 22905],
        "2026/27": [26153, 25166, 25165, 25164, 25163],
    },
}
DEFAULT_MONTHS: tuple[str, ...] = (
    "202308",
    "202309",
    "202310",
    "202311",
    "202312",
    "202401",
    "202402",
    "202403",
    "202404",
    "202405",
)

_FETCH_JS = (
    "async (url) => { const r = await fetch(url, { credentials: 'include' }); "
    "return r.ok ? await r.json() : { __error: r.status }; }"
)
_SCORE_RE = re.compile(r"^\s*\d+\s*[-:]\s*\d+\s*$")
_SEASON_4_4_RE = re.compile(r"^(\d{4})[/_-](\d{4})$")
_SEASON_4_2_RE = re.compile(r"^(\d{4})[/_-](\d{2})$")
_SEASON_2_2_RE = re.compile(r"^(\d{2})[/_-](\d{2})$")
_SEASON_YEAR_RE = re.compile(r"^(\d{4})$")
_FINISHED_STATUSES = frozenset({"FT", "F/T", "AET", "PEN", "AP", "FULLTIME", "ENDED"})
_NOT_FINISHED_STATUSES = frozenset(
    {
        "POSTP.",
        "POSTP",
        "POSTPONED",
        "CANC.",
        "CANC",
        "CANCELLED",
        "CANCELED",
        "ABD.",
        "ABD",
        "ABANDONED",
        "SUSP.",
        "SUSPENDED",
        "AWARDED",
        "HT",
        "LIVE",
        "NS",
        "TBD",
    },
)
_STATUS_AND_SCORE_KEYS = ("elapsed", "statusText", "status", "isResult", "ftScore", "score")


def _to_int_ids(values: Sequence[Any]) -> list[int]:
    """Convert raw values to positive integer match IDs, skipping invalid entries."""
    out: list[int] = []
    for val in values:
        if val is None or isinstance(val, bool):
            continue
        try:
            num = int(val)
        except (TypeError, ValueError):
            continue
        if num > 0:
            out.append(num)
    return out


def _parse_start_utc(match: Mapping[str, Any]) -> datetime | None:
    """Parse ``startTimeUtc`` or ``startTime`` as a timezone-aware UTC datetime."""
    for key in ("startTimeUtc", "startTime"):
        raw = match.get(key)
        if not isinstance(raw, str) or not raw.strip():
            continue
        try:
            dt = datetime.fromisoformat(raw.strip())
        except ValueError:
            continue
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return None


def _is_non_bool_int(value: Any) -> TypeIs[int]:
    """Return True if ``value`` is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def is_match_finished(
    match: Mapping[str, Any],
    *,
    now_utc: datetime | None = None,
) -> bool:
    """Return True only when a WhoScored fixture payload represents a completed match."""
    start_dt = _parse_start_utc(match)
    if now_utc is not None and start_dt is not None:
        cutoff = now_utc.replace(tzinfo=UTC) if now_utc.tzinfo is None else now_utc.astimezone(UTC)
        if start_dt > cutoff:
            return False

    for key in ("elapsed", "statusText"):
        raw = match.get(key)
        if isinstance(raw, str):
            norm = raw.strip().upper()
            if norm in _NOT_FINISHED_STATUSES or norm.endswith("'"):
                return False
            if norm in _FINISHED_STATUSES:
                return True

    raw_status = match.get("status")
    if _is_non_bool_int(raw_status):
        return raw_status == 6

    raw_is_result = match.get("isResult")
    if isinstance(raw_is_result, bool):
        return raw_is_result

    has_score_key = any(k in match for k in ("ftScore", "score", "homeScore", "awayScore"))
    if has_score_key:
        for key in ("ftScore", "score"):
            raw_score = match.get(key)
            if isinstance(raw_score, str) and _SCORE_RE.match(raw_score):
                return True
        return _is_non_bool_int(match.get("homeScore")) and _is_non_bool_int(
            match.get("awayScore"),
        )

    if any(k in match for k in _STATUS_AND_SCORE_KEYS):
        return False

    return start_dt is not None and (now_utc is None or start_dt <= now_utc)


def format_match_ids_json(data: Mapping[str, Mapping[str, Sequence[int]]]) -> str:
    """Format ``league -> season -> [ids]`` as JSON with each season's IDs on one line."""
    league_blocks: list[str] = []
    for league, seasons in data.items():
        lkey = json.dumps(str(league), ensure_ascii=False)
        if not seasons:
            league_blocks.append(f"  {lkey}: {{}}")
            continue
        season_lines = [
            f"    {json.dumps(str(season), ensure_ascii=False)}: "
            f"[{', '.join(str(mid) for mid in _to_int_ids(ids))}]"
            for season, ids in seasons.items()
        ]
        league_blocks.append(f"  {lkey}: {{\n" + ",\n".join(season_lines) + "\n  }")
    return "{\n" + ",\n".join(league_blocks) + "\n}\n" if league_blocks else "{}\n"


def load_match_ids(path: Path | str = MATCH_IDS_PATH) -> dict[str, dict[str, list[int]]]:
    """Load nested ``league -> season -> [match_ids]`` from a UTF-8 JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in '{path}', got {type(data).__name__}.")
    result: dict[str, dict[str, list[int]]] = {}
    for league, seasons in data.items():
        if not isinstance(seasons, dict):
            raise TypeError(
                f"Expected season mapping for '{league}' in '{path}', "
                f"got {type(seasons).__name__}.",
            )
        result[str(league)] = {str(s): _to_int_ids(ids) for s, ids in seasons.items()}
    return result


def save_match_ids(
    data: Mapping[str, Mapping[str, Sequence[int]]],
    path: Path | str = MATCH_IDS_PATH,
) -> Path:
    """Write nested ``league -> season -> [ids]`` to UTF-8 JSON (one array per season line)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(format_match_ids_json(data), encoding="utf-8")
    return out_path


def flatten_by_competition(
    data: Mapping[str, Mapping[str, Sequence[int]]],
) -> dict[str, list[int]]:
    """Collapse ``league -> season -> [ids]`` into ``league -> [ids]``."""
    return {
        str(league): [mid for ids in seasons.values() for mid in _to_int_ids(ids)]
        for league, seasons in data.items()
    }


def flatten_match_ids(data: Mapping[str, Mapping[str, Sequence[int]]]) -> list[int]:
    """Flatten nested ``league -> season -> [ids]`` into a single list of match IDs."""
    return [
        mid for seasons in data.values() for ids in seasons.values() for mid in _to_int_ids(ids)
    ]


def select_match_ids(
    data: Mapping[str, Mapping[str, Sequence[int]]] | None = None,
    *,
    leagues: Sequence[str] | None = None,
    seasons: Sequence[str] | None = None,
) -> list[int]:
    """Filter match IDs by league name (exact or substring) and/or season key."""
    source = MATCH_IDS_BY_SEASON if data is None else data
    if leagues:
        selected_leagues: list[str] = []
        seen_leagues: set[str] = set()
        for query in leagues:
            needle = query.strip().lower()
            if not needle:
                continue
            exact = [lg for lg in source if lg.lower() == needle]
            matched = exact or [lg for lg in source if needle in lg.lower()]
            if not matched:
                available = ", ".join(source.keys())
                raise ValueError(f"Unknown league '{query}'. Available: {available}")
            for lg in matched:
                if lg not in seen_leagues:
                    seen_leagues.add(lg)
                    selected_leagues.append(lg)
    else:
        selected_leagues = list(source.keys())

    season_filter = {s.strip().lower() for s in seasons if s.strip()} if seasons else None
    if season_filter:
        available_seasons = {s for lg in selected_leagues for s in source[lg]}
        available_lower = {s.lower() for s in available_seasons}
        missing = sorted(s for s in season_filter if s not in available_lower)
        if missing:
            avail_list = ", ".join(sorted(available_seasons))
            raise ValueError(
                f"Unknown season(s) {', '.join(missing)}. Available: {avail_list}",
            )

    seen_ids: set[int] = set()
    result: list[int] = []
    for lg in selected_leagues:
        for season, ids in source[lg].items():
            if season_filter and season.lower() not in season_filter:
                continue
            for mid in _to_int_ids(ids):
                if mid not in seen_ids:
                    seen_ids.add(mid)
                    result.append(mid)
    return result


def merge_match_ids(
    existing: Mapping[str, Mapping[str, Sequence[int]]],
    incoming: Mapping[str, Mapping[str, Sequence[int]]],
) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, int]]]:
    """Merge incoming nested IDs without duplicates across any league or season."""
    merged: dict[str, dict[str, list[int]]] = {}
    seen: set[int] = set()
    for league, seasons in existing.items():
        l_name = str(league)
        merged[l_name] = {}
        for season, ids in seasons.items():
            merged[l_name][str(season)] = [
                m for m in _to_int_ids(ids) if not (m in seen or seen.add(m))
            ]

    added: dict[str, dict[str, int]] = {}
    for league, seasons in incoming.items():
        l_name = str(league)
        added[l_name] = {}
        for season, ids in seasons.items():
            s_name = str(season)
            new_ids = sorted({m for m in _to_int_ids(ids) if m not in seen})
            seen.update(new_ids)
            added[l_name][s_name] = len(new_ids)
            if new_ids:
                merged.setdefault(l_name, {}).setdefault(s_name, []).extend(new_ids)
    return merged, added


def _parse_yyyymm(token: str) -> tuple[int, int]:
    """Validate and split a ``YYYYMM`` token into ``(year, month)``."""
    if not re.fullmatch(r"\d{6}", token):
        raise ValueError(f"Expected YYYYMM month format, got '{token}'.")
    year, month = int(token[:4]), int(token[4:])
    if not 1 <= month <= 12:
        raise ValueError(f"Month must be between 01 and 12 in '{token}'.")
    return year, month


def expand_month_range(spec: str) -> list[str]:
    """Expand ``YYYYMM`` or ``YYYYMM..YYYYMM`` into an ordered list of month strings."""
    cleaned = spec.strip()
    if ".." not in cleaned:
        _parse_yyyymm(cleaned)
        return [cleaned]

    parts = cleaned.split("..")
    if len(parts) != 2:
        raise ValueError(f"Invalid month range '{spec}'. Expected YYYYMM..YYYYMM.")
    year, month = _parse_yyyymm(parts[0].strip())
    end_year, end_month = _parse_yyyymm(parts[1].strip())
    if (year, month) > (end_year, end_month):
        raise ValueError(f"Month range start must be <= end in '{spec}'.")

    months: list[str] = []
    while (year, month) <= (end_year, end_month):
        months.append(f"{year:04d}{month:02d}")
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)
    return months


def months_for_season(
    season: str,
    default_months: Sequence[str] = DEFAULT_MONTHS,
    *,
    max_month: str | None = None,
) -> list[str]:
    """Return all 12 months for each year spanned by a season label."""
    cleaned = season.strip()
    if m := _SEASON_4_4_RE.match(cleaned):
        months = expand_month_range(f"{m.group(1)}01..{m.group(2)}12")
    elif m := _SEASON_4_2_RE.match(cleaned):
        months = expand_month_range(f"{m.group(1)}01..{int(m.group(1)) + 1:04d}12")
    elif m := _SEASON_2_2_RE.match(cleaned):
        months = expand_month_range(f"20{m.group(1)}01..20{m.group(2)}12")
    elif m := _SEASON_YEAR_RE.match(cleaned):
        months = expand_month_range(f"{m.group(1)}01..{m.group(1)}12")
    else:
        months = list(default_months)
    return [mo for mo in months if mo <= max_month] if max_month else months


def normalize_stage_ids(raw: StageSpec) -> list[int]:
    """Normalize a single stage ID, sequence of IDs, or group->stageId mapping into unique ints."""
    if _is_non_bool_int(raw):
        if raw < 1:
            raise ValueError(f"Stage ID must be positive, got {raw}.")
        return [int(raw)]

    if isinstance(raw, Mapping):
        values: Sequence[Any] = list(raw.values())
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        values = raw
    else:
        raise TypeError(f"Invalid stage spec {raw!r}; expected int, sequence, or mapping.")

    seen: set[int] = set()
    out: list[int] = []
    for item in values:
        if not _is_non_bool_int(item) or item < 1:
            raise ValueError(f"Each stage ID must be a positive integer, got {item!r}.")
        sid = int(item)
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    if not out:
        raise ValueError("Stage ID list cannot be empty.")
    return out


def parse_stage_spec(spec: str) -> tuple[str, str, list[int]]:
    """Parse ``"League:Season:id1[,id2,...]"`` into ``(league, season, stage_ids)``."""
    parts = spec.rsplit(":", 2)
    if len(parts) != 3:
        raise ValueError(f"Invalid stage spec '{spec}'. Expected 'League:Season:stageId[,...]'.")
    league, season, stage_raw = (p.strip() for p in parts)
    if not league or not season:
        raise ValueError(f"League and season cannot be empty in '{spec}'.")
    tokens = [tok.strip() for tok in stage_raw.split(",") if tok.strip()]
    if not tokens:
        raise ValueError(f"Stage ID cannot be empty in '{spec}'.")
    try:
        parsed_ids = [int(tok) for tok in tokens]
    except ValueError as exc:
        raise ValueError(f"Stage IDs must be integers in '{spec}'.") from exc
    return league, season, normalize_stage_ids(parsed_ids)


def extract_stage_match_ids(
    payload: Mapping[str, Any],
    stage_id: int,
    *,
    only_finished: bool = True,
    now_utc: datetime | None = None,
) -> list[int]:
    """Extract sorted unique match IDs for ``stage_id`` (finished matches only by default)."""
    tournaments = payload.get("tournaments")
    if not isinstance(tournaments, list):
        return []
    cutoff = now_utc if now_utc is not None else (datetime.now(UTC) if only_finished else None)
    ids: set[int] = set()
    for tournament in tournaments:
        if not isinstance(tournament, Mapping) or tournament.get("stageId") != stage_id:
            continue
        matches = tournament.get("matches")
        if not isinstance(matches, list):
            continue
        for match in matches:
            if not isinstance(match, Mapping):
                continue
            if only_finished and not is_match_finished(match, now_utc=cutoff):
                continue
            ids.update(_to_int_ids([match.get("id")]))
    return sorted(ids)


def _find_whoscored_page(browser: Any) -> Any:
    """Return the first open browser tab whose URL belongs to ``whoscored.com``."""
    for context in browser.contexts:
        for page in context.pages:
            if "whoscored.com" in str(getattr(page, "url", "")).lower():
                return page
    raise RuntimeError(
        "No open 'whoscored.com' tab found in the debug Chrome window. "
        "Open https://www.whoscored.com/ there (wait past Cloudflare) and re-run.",
    )


@dataclass(frozen=True)
class SeasonComparison:
    """Comparison summary between local JSON IDs and WhoScored fixtures for one season."""

    league: str
    season: str
    json_count: int
    remote_finished: int
    remote_total: int
    missing_ids: tuple[int, ...]
    extra_ids: tuple[int, ...]


def compare_match_ids(
    existing: Mapping[str, Mapping[str, Sequence[int]]],
    remote_selected: Mapping[str, Mapping[str, Sequence[int]]],
    remote_all: Mapping[str, Mapping[str, Sequence[int]]] | None = None,
) -> list[SeasonComparison]:
    """Compare local JSON IDs against WhoScored selected (finished) and total fixture IDs."""
    all_source = remote_all if remote_all is not None else remote_selected
    rows: list[SeasonComparison] = []
    for league, seasons in remote_selected.items():
        for season, sel_ids in seasons.items():
            json_set = set(_to_int_ids(existing.get(league, {}).get(season, ())))
            sel_set = set(_to_int_ids(sel_ids))
            all_set = set(_to_int_ids(all_source.get(league, {}).get(season, ())))
            rows.append(
                SeasonComparison(
                    league=str(league),
                    season=str(season),
                    json_count=len(json_set),
                    remote_finished=len(sel_set),
                    remote_total=len(all_set),
                    missing_ids=tuple(sorted(sel_set - json_set)),
                    extra_ids=tuple(sorted(json_set - all_set)),
                ),
            )
    return rows


def format_comparison_report(rows: Sequence[SeasonComparison]) -> str:
    """Render an aligned ``JSON vs WhoScored`` comparison table with a TOTAL footer."""
    if not rows:
        return "No seasons to compare."

    def _status(row: SeasonComparison) -> str:
        parts: list[str] = []
        if row.missing_ids:
            parts.append(f"+{len(row.missing_ids)} new")
        if row.extra_ids:
            parts.append(f"-{len(row.extra_ids)} extra")
        return ", ".join(parts) if parts else "OK"

    league_w = max(len("League"), max(len(r.league) for r in rows))
    season_w = max(len("Season"), max(len(r.season) for r in rows))
    header = (
        f"{'League':<{league_w}} | {'Season':<{season_w}} | {'JSON':>5} | "
        f"{'Finished':>8} | {'All':>5} | {'+Missing':>8} | {'Extra':>5} | Status"
    )
    sep = "-" * len(header)
    lines = ["=== Comparison: JSON vs WhoScored ===", header, sep]
    for r in rows:
        lines.append(
            f"{r.league:<{league_w}} | {r.season:<{season_w}} | {r.json_count:>5} | "
            f"{r.remote_finished:>8} | {r.remote_total:>5} | {len(r.missing_ids):>8} | "
            f"{len(r.extra_ids):>5} | {_status(r)}",
        )

    tot_json = sum(r.json_count for r in rows)
    tot_fin = sum(r.remote_finished for r in rows)
    tot_all = sum(r.remote_total for r in rows)
    tot_miss = sum(len(r.missing_ids) for r in rows)
    tot_extra = sum(len(r.extra_ids) for r in rows)
    tot_parts: list[str] = []
    if tot_miss:
        tot_parts.append(f"+{tot_miss} new")
    if tot_extra:
        tot_parts.append(f"-{tot_extra} extra")
    tot_status = ", ".join(tot_parts) if tot_parts else "OK"
    total_line = (
        f"{'TOTAL':<{league_w}} | {'':<{season_w}} | {tot_json:>5} | "
        f"{tot_fin:>8} | {tot_all:>5} | {tot_miss:>8} | {tot_extra:>5} | {tot_status}"
    )
    lines.extend((sep, total_line))
    return "\n".join(lines)


def _count_stage_month_requests(
    stages: Mapping[str, Mapping[str, StageSpec]],
    months: Sequence[str] | Mapping[tuple[str, str], Sequence[str]],
) -> int:
    """Count total WhoScored tournament-month HTTP requests to perform."""
    total = 0
    for league, seasons in stages.items():
        for season, raw_stage in seasons.items():
            stage_months = months[(league, season)] if isinstance(months, Mapping) else months
            total += len(normalize_stage_ids(raw_stage)) * len(stage_months)
    return total


def _fetch_stage_month(
    page: Any,
    stage_id: int,
    month: str,
    sel_ids: set[int],
    all_ids: set[int],
    *,
    only_finished: bool,
    cutoff: datetime | None,
) -> None:
    """Fetch one tournament-month JSON payload and update ID sets in place."""
    url = (
        f"https://www.whoscored.com/tournaments/{stage_id}/data/"
        f"?d={month}&isAggregate=false"
    )
    try:
        data = page.evaluate(_FETCH_JS, url)
        if isinstance(data, dict) and "__error" in data:
            logger.warning("stageId=%s [%s] HTTP %s", stage_id, month, data["__error"])
        elif isinstance(data, Mapping):
            before = len(sel_ids)
            sel_ids.update(
                extract_stage_match_ids(
                    data,
                    stage_id,
                    only_finished=only_finished,
                    now_utc=cutoff,
                ),
            )
            all_ids.update(
                extract_stage_match_ids(
                    data,
                    stage_id,
                    only_finished=False,
                ),
            )
            logger.debug(
                "stageId=%s [%s] +%d (total: %d)",
                stage_id,
                month,
                len(sel_ids) - before,
                len(sel_ids),
            )
        else:
            logger.warning(
                "stageId=%s [%s] Unexpected response: %s",
                stage_id,
                month,
                type(data).__name__,
            )
    except Exception as exc:  # ruff: ignore[catch-exception-or-base-exception]
        logger.error("stageId=%s [%s] %s", stage_id, month, exc)


def scrape_match_ids_with_totals(
    stages: Mapping[str, Mapping[str, StageSpec]],
    months: Sequence[str] | Mapping[tuple[str, str], Sequence[str]],
    *,
    cdp_url: str = DEFAULT_CDP_URL,
    month_delay: float = 0.6,
    league_delay: float = 1.5,
    only_finished: bool = True,
    now_utc: datetime | None = None,
    show_progress: bool = True,
) -> tuple[dict[str, dict[str, list[int]]], dict[str, dict[str, list[int]]]]:
    """Fetch selected and total WhoScored match IDs in a single CDP pass."""
    from playwright.sync_api import sync_playwright

    ensure_logging()
    cutoff = now_utc if now_utc is not None else (datetime.now(UTC) if only_finished else None)
    selected_results: dict[str, dict[str, list[int]]] = {}
    all_results: dict[str, dict[str, list[int]]] = {}
    total_requests = _count_stage_month_requests(stages, months)

    with sync_playwright() as playwright:
        try:
            browser = playwright.chromium.connect_over_cdp(cdp_url)
        except Exception as exc:
            raise RuntimeError(
                f"Could not connect to Chrome CDP at '{cdp_url}'. Start Chrome first:\n"
                '  & "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe" '
                '--remote-debugging-port=9222 --user-data-dir="$env:TEMP\\chrome-debug"',
            ) from exc
        page = _find_whoscored_page(browser)

        with create_progress(disable=not show_progress) as progress:
            task_id = progress.add_task(
                "Scraping WhoScored match IDs",
                total=total_requests,
                status="",
            )
            for league, seasons in stages.items():
                selected_results[league] = {}
                all_results[league] = {}
                for season, raw_stage in seasons.items():
                    stage_ids = normalize_stage_ids(raw_stage)
                    stage_months = (
                        months[(league, season)] if isinstance(months, Mapping) else months
                    )
                    sel_ids: set[int] = set()
                    all_ids: set[int] = set()
                    for stage_id in stage_ids:
                        logger.debug("Scraping %s | %s (stageId=%s)", league, season, stage_id)
                        for month in stage_months:
                            progress.update(
                                task_id,
                                status=f"{league} {season} [{month}] (total={len(sel_ids)})",
                            )
                            _fetch_stage_month(
                                page,
                                stage_id,
                                month,
                                sel_ids,
                                all_ids,
                                only_finished=only_finished,
                                cutoff=cutoff,
                            )
                            progress.advance(task_id, 1)
                            if month_delay > 0:
                                time.sleep(month_delay)
                    selected_results[league][season] = sorted(sel_ids)
                    all_results[league][season] = sorted(all_ids)
                    if league_delay > 0:
                        time.sleep(league_delay)
            progress.update(task_id, status="")
    return selected_results, all_results


def scrape_match_ids(
    stages: Mapping[str, Mapping[str, StageSpec]],
    months: Sequence[str] | Mapping[tuple[str, str], Sequence[str]],
    *,
    cdp_url: str = DEFAULT_CDP_URL,
    month_delay: float = 0.6,
    league_delay: float = 1.5,
    only_finished: bool = True,
    now_utc: datetime | None = None,
    show_progress: bool = True,
) -> dict[str, dict[str, list[int]]]:
    """Fetch WhoScored match IDs over an existing Chromium CDP session (lazy Playwright import)."""
    selected, _ = scrape_match_ids_with_totals(
        stages,
        months,
        cdp_url=cdp_url,
        month_delay=month_delay,
        league_delay=league_delay,
        only_finished=only_finished,
        now_utc=now_utc,
        show_progress=show_progress,
    )
    return selected


def _parse_cli_args() -> argparse.Namespace:
    """Parse CLI arguments for fetching and merging WhoScored match IDs."""
    cli = argparse.ArgumentParser(description="Scrape WhoScored match IDs into match_ids.json.")
    cli.add_argument(
        "--stage",
        action="append",
        help="League:Season:stageId[,stageId2,...] (repeatable).",
    )
    cli.add_argument("--months", nargs="+", help="YYYYMM or YYYYMM..YYYYMM (overrides auto).")
    cli.add_argument("--cdp-url", default=DEFAULT_CDP_URL, help="Chromium CDP endpoint URL.")
    cli.add_argument("--output", type=Path, default=MATCH_IDS_PATH, help="Target JSON path.")
    cli.add_argument("--dry-run", action="store_true", help="Print changes without saving.")
    cli.add_argument(
        "--check",
        action="store_true",
        help="Print JSON vs WhoScored comparison report without saving.",
    )
    cli.add_argument(
        "--include-upcoming",
        action="store_true",
        help="Include scheduled, postponed, and live matches (default: finished only).",
    )
    cli.add_argument("--month-delay", type=float, default=0.6, help="Delay between months (s).")
    cli.add_argument("--league-delay", type=float, default=1.5, help="Delay between leagues (s).")
    add_logging_args(cli)
    return cli.parse_args()


def main() -> None:
    """CLI entry point for scraping and merging WhoScored match IDs."""
    args = _parse_cli_args()
    setup_logging(verbose=args.verbose, quiet=args.quiet)
    only_finished = not args.include_upcoming
    now_utc = datetime.now(UTC)
    max_month = now_utc.strftime("%Y%m") if only_finished else None

    if args.stage:
        stages: dict[str, dict[str, list[int]]] = {}
        for spec in args.stage:
            league, season, stage_ids = parse_stage_spec(spec)
            existing_sids = stages.setdefault(league, {}).setdefault(season, [])
            existing_sids.extend(sid for sid in stage_ids if sid not in existing_sids)
    else:
        stages = {
            league: {s: normalize_stage_ids(raw) for s, raw in seasons.items()}
            for league, seasons in DEFAULT_STAGES.items()
        }

    if args.months:
        shared_months = list(
            dict.fromkeys(m for spec in args.months for m in expand_month_range(spec)),
        )
        months_arg: list[str] | dict[tuple[str, str], list[str]] = shared_months
    else:
        months_arg = {
            (league, season): months_for_season(season, max_month=max_month)
            for league, seasons in stages.items()
            for season in seasons
        }

    existing = load_match_ids(args.output) if args.output.exists() else {}
    incoming, remote_all = scrape_match_ids_with_totals(
        stages,
        months_arg,
        cdp_url=args.cdp_url,
        month_delay=args.month_delay,
        league_delay=args.league_delay,
        only_finished=only_finished,
        now_utc=now_utc,
        show_progress=not args.quiet,
    )
    comparison = compare_match_ids(existing, incoming, remote_all)
    print(format_comparison_report(comparison))

    merged, added = merge_match_ids(existing, incoming)
    total = sum(len(ids) for seasons in merged.values() for ids in seasons.values())
    new_total = sum(n for seasons in added.values() for n in seasons.values())

    if args.dry_run or args.check:
        label = "Check" if args.check else "Dry run"
        logger.info("%s: +%d new (would total: %d)", label, new_total, total)
        return
    saved_path = save_match_ids(merged, args.output)
    logger.info("Saved %d (+%d) to %s", total, new_total, saved_path)


MATCH_IDS_BY_SEASON: dict[str, dict[str, list[int]]] = (
    load_match_ids() if MATCH_IDS_PATH.exists() else {}
)
MATCH_IDS_BY_COMPETITION: dict[str, list[int]] = flatten_by_competition(MATCH_IDS_BY_SEASON)
DEFAULT_MATCH_IDS: list[int] = flatten_match_ids(MATCH_IDS_BY_SEASON)

__all__ = [
    "DEFAULT_CDP_URL",
    "DEFAULT_MATCH_IDS",
    "DEFAULT_MONTHS",
    "DEFAULT_STAGES",
    "MATCH_IDS_BY_COMPETITION",
    "MATCH_IDS_BY_SEASON",
    "MATCH_IDS_PATH",
    "SeasonComparison",
    "compare_match_ids",
    "expand_month_range",
    "extract_stage_match_ids",
    "flatten_by_competition",
    "flatten_match_ids",
    "format_comparison_report",
    "format_match_ids_json",
    "is_match_finished",
    "load_match_ids",
    "merge_match_ids",
    "months_for_season",
    "normalize_stage_ids",
    "parse_stage_spec",
    "save_match_ids",
    "scrape_match_ids",
    "scrape_match_ids_with_totals",
    "select_match_ids",
]


if __name__ == "__main__":
    main()

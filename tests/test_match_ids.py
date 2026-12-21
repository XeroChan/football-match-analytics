"""Tests for `src.match_ids` nested catalogue, JSON I/O, merging, and scraping helpers."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import pytest

from src.match_ids import (
    DEFAULT_MATCH_IDS,
    DEFAULT_MONTHS,
    MATCH_IDS_BY_COMPETITION,
    MATCH_IDS_BY_SEASON,
    SeasonComparison,
    _find_whoscored_page,
    compare_match_ids,
    expand_month_range,
    extract_stage_match_ids,
    flatten_match_ids,
    format_comparison_report,
    format_match_ids_json,
    is_match_finished,
    load_match_ids,
    merge_match_ids,
    months_for_season,
    normalize_stage_ids,
    parse_stage_spec,
    save_match_ids,
    select_match_ids,
)


def test_no_duplicate_match_ids_within_competition() -> None:
    """Checks that no competition list in `MATCH_IDS_BY_COMPETITION` repeats a match ID."""
    duplicates: list[str] = []
    for competition, match_ids in MATCH_IDS_BY_COMPETITION.items():
        counts = Counter(match_ids)
        repeated = sorted((mid, cnt) for mid, cnt in counts.items() if cnt > 1)
        if repeated:
            details = ", ".join(f"{mid} (x{cnt})" for mid, cnt in repeated)
            duplicates.append(f"{competition}: {details}")

    assert not duplicates, "Duplicate match ID(s) found within competitions:\n  " + "\n  ".join(
        duplicates,
    )


def test_no_duplicate_match_ids_across_competitions() -> None:
    """Checks that no match ID appears in more than one competition."""
    competitions_by_id: dict[int, list[str]] = defaultdict(list)
    for competition, match_ids in MATCH_IDS_BY_COMPETITION.items():
        for match_id in set(match_ids):
            competitions_by_id[match_id].append(competition)

    cross_duplicates = sorted(
        (mid, comps) for mid, comps in competitions_by_id.items() if len(comps) > 1
    )
    assert not cross_duplicates, "Match ID(s) found in multiple competitions:\n  " + "\n  ".join(
        f"{mid}: {', '.join(comps)}" for mid, comps in cross_duplicates
    )


def test_default_match_ids_has_no_duplicates() -> None:
    """Checks that the flattened `DEFAULT_MATCH_IDS` list contains only unique IDs."""
    assert flatten_match_ids(MATCH_IDS_BY_SEASON) == DEFAULT_MATCH_IDS
    counts = Counter(DEFAULT_MATCH_IDS)
    duplicates = sorted((mid, cnt) for mid, cnt in counts.items() if cnt > 1)
    assert not duplicates, "Duplicate match ID(s) found in DEFAULT_MATCH_IDS:\n  " + "\n  ".join(
        f"{mid} (x{cnt})" for mid, cnt in duplicates
    )


def test_save_and_load_match_ids_roundtrip(tmp_path: Path) -> None:
    """Saving writes nested leagues/seasons with each season array on one line."""
    sample = {
        "Premier League (England)": {
            "2023/24": list(range(100, 112)),
            "2024/25": [],
        },
        "Empty League": {},
    }
    formatted = format_match_ids_json(sample)
    assert (
        '    "2023/24": [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111],' in formatted
    )
    assert '    "2024/25": []' in formatted
    assert '  "Empty League": {}' in formatted

    target = tmp_path / "nested" / "match_ids.json"
    saved = save_match_ids(sample, target)
    assert saved == target
    assert load_match_ids(target) == sample


def test_find_whoscored_page_selects_matching_tab() -> None:
    """Picks the whoscored.com tab regardless of tab order and fails clearly when missing."""

    class _Page:
        def __init__(self, url: str) -> None:
            self.url = url

    class _Context:
        def __init__(self, pages: list[_Page]) -> None:
            self.pages = pages

    class _Browser:
        def __init__(self, contexts: list[_Context]) -> None:
            self.contexts = contexts

    ws_page = _Page("https://www.whoscored.com/matches/1729190/live")
    browser = _Browser([_Context([_Page("chrome://newtab/"), ws_page])])
    assert _find_whoscored_page(browser) is ws_page

    browser_empty = _Browser([_Context([_Page("https://example.com/")])])
    with pytest.raises(RuntimeError, match=r"whoscored\.com"):
        _find_whoscored_page(browser_empty)


def test_merge_match_ids_deduplicates_across_leagues_and_seasons() -> None:
    """Merging appends only globally unseen IDs in sorted order per league and season."""
    existing = {
        "League A": {"2023/24": [10, 5, 10]},
        "League B": {"2023/24": [20]},
    }
    incoming = {
        "League A": {
            "2023/24": [30, 5, 20, 25, 25],
            "2024/25": [30, 50, 40],
        },
        "League C": {"2024/25": [20, 60]},
    }
    merged, added = merge_match_ids(existing, incoming)
    assert merged == {
        "League A": {
            "2023/24": [10, 5, 25, 30],
            "2024/25": [40, 50],
        },
        "League B": {"2023/24": [20]},
        "League C": {"2024/25": [60]},
    }
    assert added == {
        "League A": {"2023/24": 2, "2024/25": 2},
        "League C": {"2024/25": 1},
    }


def test_expand_month_range_single_cross_year_and_invalid() -> None:
    """Supports single YYYYMM, cross-year ranges, and rejects malformed specs."""
    assert expand_month_range("202405") == ["202405"]
    assert expand_month_range("202311..202402") == ["202311", "202312", "202401", "202402"]

    for bad in ("202413", "202400", "2024-05", "202405..202401", "202401..202402..202403"):
        with pytest.raises(ValueError):
            expand_month_range(bad)


def test_normalize_stage_ids_accepts_int_list_and_group_mapping() -> None:
    """Accepts a single int, list of ints, or group->stageId mapping and deduplicates."""
    assert normalize_stage_ids(22076) == [22076]
    assert normalize_stage_ids([22501, 22502, 22501]) == [22501, 22502]
    assert normalize_stage_ids({"Group A": 22501, "Group B": 22502, "Dup": 22501}) == [
        22501,
        22502,
    ]
    for bad in ([], {}, 0, -5, True, "22076", [22076, 0], {"Group A": False}):
        with pytest.raises((TypeError, ValueError)):
            normalize_stage_ids(bad)  # type: ignore[arg-type]


def test_parse_stage_spec_valid_and_invalid() -> None:
    """Parses League:Season:stageId[,...] specs including colons in league names."""
    assert parse_stage_spec("Premier League (England):2023/24:22076") == (
        "Premier League (England)",
        "2023/24",
        [22076],
    )
    assert parse_stage_spec("Champions League (Europe):2023/24:22501, 22502, 22501") == (
        "Champions League (Europe)",
        "2023/24",
        [22501, 22502],
    )
    assert parse_stage_spec("Cup: Round 1:2024:99") == ("Cup: Round 1", "2024", [99])

    for bad in (
        "no_colon",
        "League:22076",
        ":2024:22076",
        "League::22076",
        "League:2024:",
        "League:2024:abc",
        "L:S:0",
    ):
        with pytest.raises(ValueError):
            parse_stage_spec(bad)


def test_extract_stage_match_ids_filters_and_cleans_payload() -> None:
    """Extracts sorted unique positive match IDs only for the requested stageId."""
    payload = {
        "tournaments": [
            {
                "stageId": 22076,
                "matches": [
                    {"id": 200},
                    {"id": "100"},
                    {"id": 200},
                    {"id": None},
                    {"id": True},
                    {"id": "bad"},
                    {"id": -1},
                    "not_a_dict",
                ],
            },
            {"stageId": 99999, "matches": [{"id": 300}]},
        ],
    }
    assert extract_stage_match_ids(payload, 22076, only_finished=False) == [100, 200]
    assert extract_stage_match_ids({}, 22076) == []


def test_is_match_finished_and_extract_filtering() -> None:
    """Accepts finished fixtures and excludes unplayed, postponed, live, and future matches."""
    now = datetime(2026, 12, 20, 20, 0, tzinfo=UTC)
    past = "2026-12-10T15:00:00Z"
    future = "2026-12-25T15:00:00Z"

    finished_cases = [
        {"id": 1, "startTimeUtc": past, "elapsed": "FT"},
        {"id": 2, "startTimeUtc": past, "elapsed": "AET"},
        {"id": 3, "startTimeUtc": past, "elapsed": "Pen"},
        {"id": 4, "startTimeUtc": past, "status": 6},
        {"id": 5, "startTimeUtc": past, "isResult": True},
        {"id": 6, "startTimeUtc": past, "ftScore": "2 : 1"},
    ]
    unplayed_cases = [
        {"id": 10, "startTimeUtc": past, "status": 1, "ftScore": ""},
        {"id": 11, "startTimeUtc": past, "elapsed": "", "ftScore": ""},
        {"id": 12, "startTimeUtc": past, "isResult": False},
        {"id": 13, "startTimeUtc": past, "elapsed": "Postp."},
        {"id": 14, "startTimeUtc": past, "elapsed": "Canc."},
        {"id": 15, "startTimeUtc": past, "elapsed": "67'"},
        {"id": 16, "startTimeUtc": past, "elapsed": "HT"},
        {"id": 17, "startTimeUtc": future, "elapsed": "FT"},
    ]

    for case in finished_cases:
        assert is_match_finished(case, now_utc=now) is True, case
    for case in unplayed_cases:
        assert is_match_finished(case, now_utc=now) is False, case

    payload = {"tournaments": [{"stageId": 22076, "matches": [*finished_cases, *unplayed_cases]}]}
    assert extract_stage_match_ids(payload, 22076, only_finished=True, now_utc=now) == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert extract_stage_match_ids(payload, 22076, only_finished=False, now_utc=now) == [
        1,
        2,
        3,
        4,
        5,
        6,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
    ]


def test_months_for_season_infers_ranges_and_clips_future() -> None:
    """Queries all 12 months for every year spanned by a season and clips future months."""
    full_2024_2025 = [f"{y}{m:02d}" for y in (2024, 2025) for m in range(1, 13)]
    assert months_for_season("2024/25") == full_2024_2025
    assert months_for_season("2024/2025") == full_2024_2025
    assert months_for_season("24_25") == full_2024_2025
    assert months_for_season("2026/27", max_month="202612") == [
        f"2026{m:02d}" for m in range(1, 13)
    ]
    assert months_for_season("2024") == [f"2024{m:02d}" for m in range(1, 13)]
    assert months_for_season("unknown") == list(DEFAULT_MONTHS)


def test_compare_match_ids_and_format_report() -> None:
    """Computes missing/extra IDs against finished and total fixtures and formats the report."""
    existing = {
        "League A": {
            "2024/25": [1, 2],
            "2025/26": [10, 99],
        },
    }
    remote_selected = {
        "League A": {
            "2024/25": [1, 2],
            "2025/26": [10, 11, 12],
        },
        "League B": {
            "2025/26": [20],
        },
    }
    remote_all = {
        "League A": {
            "2024/25": [1, 2],
            "2025/26": [10, 11, 12, 13],
        },
        "League B": {
            "2025/26": [20, 21],
        },
    }

    rows = compare_match_ids(existing, remote_selected, remote_all)
    assert rows == [
        SeasonComparison("League A", "2024/25", 2, 2, 2, (), ()),
        SeasonComparison("League A", "2025/26", 2, 3, 4, (11, 12), (99,)),
        SeasonComparison("League B", "2025/26", 0, 1, 2, (20,), ()),
    ]

    report = format_comparison_report(rows)
    assert "Comparison: JSON vs WhoScored" in report
    assert "OK" in report
    assert "+2 new, -1 extra" in report
    assert "+1 new" in report
    assert "TOTAL" in report
    assert "+3 new, -1 extra" in report
    assert format_comparison_report([]) == "No seasons to compare."


def test_select_match_ids_by_league_and_season() -> None:
    """Filters by exact/substring league name and season key and rejects unknown queries."""
    data = {
        "Premier League (England)": {"2023/24": [1, 2], "2024/25": [3]},
        "Premier League (Russia)": {"2024/25": [4]},
        "LaLiga (Spain)": {"2023/24": [5], "2024/25": [6]},
    }
    assert select_match_ids(data) == [1, 2, 3, 4, 5, 6]
    assert select_match_ids(data, leagues=["premier league (england)"]) == [1, 2, 3]
    assert select_match_ids(data, leagues=["premier"]) == [1, 2, 3, 4]
    assert select_match_ids(data, leagues=["laliga"], seasons=["2024/25"]) == [6]
    assert select_match_ids(data, seasons=["2023/24"]) == [1, 2, 5]

    with pytest.raises(ValueError, match="Unknown league"):
        select_match_ids(data, leagues=["NoSuchLeague"])
    with pytest.raises(ValueError, match="Unknown season"):
        select_match_ids(data, leagues=["laliga"], seasons=["2099/00"])

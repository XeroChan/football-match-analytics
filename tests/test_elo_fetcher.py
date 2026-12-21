"""Offline unit tests for ClubElo HTML/JSON parsing, causal lookup, and matching."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.elo_fetcher import (
    build_match_elo_table,
    expected_home_win_prob,
    load_match_metadata,
    lookup_rating_asof,
    match_club_in_directory,
    parse_club_history_html,
    parse_ranking_html,
)

SAMPLE_RANKING_HTML = """
<table>
<tr><td class="l"><a href="/ENG"></a> <span class="min481"><small>1</small></span>
<a href="/Liverpool"><span class="NonAst">LIV</span><span class="Ast">Liverpool</span></a>
</td><td class="r">1985</td></tr>
<tr><td class="l"><a href="/ENG"></a> <span class="min481"><small>15</small></span>
<a href="/ManUnited"><span class="NonAst">MNU</span><span class="Ast">Man United</span></a>
</td><td class="r">1790</td></tr>
<tr><td class="l"><a href="/ENG"></a> <span class="min481"><small>90</small></span>
<a href="/Swansea"><span class="NonAst">SWA</span><span class="Ast">Swansea</span></a>
</td><td class="r">1540</td></tr>
<tr><td class="l"><a href="/GER"></a> <span class="min481"><small>12</small></span>
<a href="/RBLeipzig"><span class="NonAst">RBL</span><span class="Ast">RB Leipzig</span></a>
</td><td class="r">1870</td></tr>
<tr><td class="l"><a href="/BRA"></a> <span class="min481"><small>20</small></span>
<a href="/atletico-mineiro"><span class="NonAst">CAM</span>
<span class="Ast">Atlético Mineiro</span></a>
</td><td class="r">1725</td></tr>
<tr><td class="l"><a href="/USA"></a> <span class="min481"><small>174</small></span>
<a href="/intermiami"><span class="NonAst">INM</span><span class="Ast">Inter Miami</span></a>
</td><td class="r">1650</td></tr>
</table>
"""

SAMPLE_CLUB_HTML = """
<script>
const spec = {"datasets": {"ts": [
  {"Date": "2024-03-08T00:00:00", "Elo": 1945.25, "Golo": 1.12, "segment_id": 0},
  {"Date": "2024-03-09T00:00:00", "Elo": 1950.50, "Golo": 1.15, "segment_id": 0},
  {"Date": "2024-03-11T00:00:00", "Elo": 1962.00, "Golo": 1.25, "segment_id": 0}
]}};
</script>
"""


def _write_meta_csv(
    data_dir: Path,
    *,
    match_id: int,
    start_date: str,
    home_team: str,
    home_country: str,
    away_team: str,
    away_country: str,
) -> None:
    """Write a minimal per-match metadata CSV matching WhoScored export columns."""
    df = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "start_date": start_date,
                "home_team_id": match_id * 10 + 1,
                "away_team_id": match_id * 10 + 2,
                "home_team_name": home_team,
                "away_team_name": away_team,
                "home_country_name": home_country,
                "away_country_name": away_country,
            },
        ],
    )
    df.to_csv(data_dir / f"match_{match_id}_metadata.csv", index=False)


def test_parse_ranking_and_history_html_and_causal_lookup() -> None:
    """HTML parsers extract club slugs/histories and causal lookup ignores future dates."""
    directory = parse_ranking_html(SAMPLE_RANKING_HTML)
    assert len(directory) == 6
    assert set(directory["slug"]) == {
        "Liverpool",
        "ManUnited",
        "Swansea",
        "RBLeipzig",
        "atletico-mineiro",
        "intermiami",
    }

    hist = parse_club_history_html(SAMPLE_CLUB_HTML)
    assert list(hist["date"]) == ["2024-03-08", "2024-03-09", "2024-03-11"]

    elo, golo, asof = lookup_rating_asof(hist, "2024-03-10")
    assert elo == pytest.approx(1950.50)
    assert golo == pytest.approx(1.15)
    assert asof == "2024-03-09"

    assert lookup_rating_asof(hist, "2024-03-01") == (None, None, None)


def test_load_match_metadata_and_country_scoped_matching(tmp_path: Path) -> None:
    """Metadata loader sets prior-day elo_date; matcher handles Wales, BRA, USA, and rejects NT."""
    _write_meta_csv(
        tmp_path,
        match_id=101,
        start_date="2024-03-10T15:00:00",
        home_team="Liverpool",
        home_country="England",
        away_team="Swansea",
        away_country="Wales",
    )
    meta = load_match_metadata(tmp_path)
    assert meta.loc[0, "start_date"] == "2024-03-10"
    assert meta.loc[0, "elo_date"] == "2024-03-09"

    directory = parse_ranking_html(SAMPLE_RANKING_HTML)
    assert match_club_in_directory("Liverpool", "England", directory) == (
        "Liverpool",
        "Liverpool",
        "exact",
    )
    assert match_club_in_directory("Man Utd", "England", directory) == (
        "Man United",
        "ManUnited",
        "alias",
    )
    assert match_club_in_directory("Swansea", "Wales", directory) == (
        "Swansea",
        "Swansea",
        "exact",
    )
    assert match_club_in_directory("RBL", "Germany", directory) == (
        "RB Leipzig",
        "RBLeipzig",
        "alias",
    )
    assert match_club_in_directory("Atletico MG", "Brazil", directory) == (
        "Atlético Mineiro",
        "atletico-mineiro",
        "alias",
    )
    assert match_club_in_directory("Inter Miami CF", "USA", directory)[1] == "intermiami"
    assert match_club_in_directory("Wales", "Wales", directory) == (None, None, "national_team")
    assert match_club_in_directory("Czechia", "Czech Republic", directory) == (
        None,
        None,
        "national_team",
    )


def test_build_match_elo_table_offline_cache_only(tmp_path: Path) -> None:
    """Table builder runs offline from cached ranking.html and club CSVs without lookahead."""
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "elo_cache"
    clubs_dir = cache_dir / "clubs"
    data_dir.mkdir(parents=True, exist_ok=True)
    clubs_dir.mkdir(parents=True, exist_ok=True)

    (cache_dir / "ranking.html").write_text(SAMPLE_RANKING_HTML, encoding="utf-8")
    (clubs_dir / "Liverpool.csv").write_text(
        "date,elo,golo\n2024-03-09,1950.0,1.15\n2024-03-10,1965.0,1.25\n",
        encoding="utf-8",
    )
    (clubs_dir / "ManUnited.csv").write_text(
        "date,elo,golo\n2024-03-08,1800.0,0.45\n2024-03-11,1790.0,0.40\n",
        encoding="utf-8",
    )

    _write_meta_csv(
        data_dir,
        match_id=1,
        start_date="2024-03-10T16:30:00",
        home_team="Liverpool",
        home_country="England",
        away_team="Man Utd",
        away_country="England",
    )
    _write_meta_csv(
        data_dir,
        match_id=2,
        start_date="2024-03-10T20:00:00",
        home_team="Wales",
        home_country="Wales",
        away_team="Czechia",
        away_country="Czech Republic",
    )

    out_path = tmp_path / "match_elo.csv"
    df = build_match_elo_table(
        data_dir=data_dir,
        output_path=out_path,
        cache_dir=cache_dir,
        allow_network=False,
    )

    assert out_path.exists()
    assert len(df) == 2

    m1 = df.loc[df["match_id"] == 1].iloc[0]
    assert m1["elo_date"] == "2024-03-09"
    assert m1["home_elo_asof_date"] == "2024-03-09"
    assert m1["away_elo_asof_date"] == "2024-03-08"
    assert m1["home_elo"] == pytest.approx(1950.0)
    assert m1["away_elo"] == pytest.approx(1800.0)
    assert m1["elo_diff"] == pytest.approx(150.0)
    assert m1["golo_diff"] == pytest.approx(0.70)
    expected_p = expected_home_win_prob(1950.0, 1800.0)
    assert m1["home_expected_win"] == pytest.approx(expected_p, abs=1e-4)
    assert bool(m1["has_both_elo"]) is True

    m2 = df.loc[df["match_id"] == 2].iloc[0]
    assert bool(m2["has_both_elo"]) is False
    assert m2["home_match_method"] == "national_team"


def test_alias_overrides_b_team_and_localized_countries() -> None:
    """Explicit aliases beat reserve-team exact matches and localized country names resolve."""
    directory = pd.DataFrame(
        [
            {"country_code": "ESP", "slug": "Valladolid", "club_name": "Valladolid"},
            {"country_code": "ESP", "slug": "real-valladolid-b", "club_name": "Real Valladolid"},
            {"country_code": "ESP", "slug": "Depor", "club_name": "Depor"},
            {"country_code": "ESP", "slug": "Barcelona", "club_name": "Barcelona"},
            {"country_code": "ENG", "slug": "Leeds", "club_name": "Leeds"},
        ],
    )

    assert match_club_in_directory("Real Valladolid", "Spain", directory) == (
        "Valladolid",
        "Valladolid",
        "alias",
    )
    assert match_club_in_directory("Deportivo", "Spain", directory) == (
        "Depor",
        "Depor",
        "alias",
    )
    assert match_club_in_directory("Barcelona", "Spagna", directory) == (
        "Barcelona",
        "Barcelona",
        "exact",
    )
    assert match_club_in_directory("Leeds", "İngiltere", directory) == (
        "Leeds",
        "Leeds",
        "exact",
    )

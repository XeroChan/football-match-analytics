"""Unit and integration tests for `WhoScoredScraper` and `MatchDataExporter`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Self

import pandas as pd
import pytest

from src.exporter import MatchDataExporter
from src.main import _find_exported_match_ids, format_leagues_table, parse_cli_args, run_pipeline
from src.parser import parse_match
from src.scraper import WhoScoredScraper, WhoScoredScraperError
from tests.conftest import RAW_DIR, RAW_FILES


def test_scraper_html_fallback_preserves_lookup_tables() -> None:
    """Checks HTML fallback preserves `matchCentreData` and lookup tables.

    Verifies `extract_all_from_html` recovers every dictionary in
    `SAVED_PAGE_ARG_MAP` just like the primary JS path.
    """
    html = """
    <script>
    require.config.params["args"] = {
        matchCentreData: {"score": "2 : 1", "events": [{"id": 1}]},
        matchCentreEventTypeJson: {"pass": 1, "goal": 16},
        formationIdNameMappings: {"2": "442"}
    };
    </script>
    """
    extracted = WhoScoredScraper.extract_all_from_html(html, match_id=999)
    assert extracted is not None
    assert extracted["matchId"] == 999
    assert extracted["_sourceUrl"] == "https://www.whoscored.com/matches/999/live/"
    assert extracted["_matchCentreEventTypeJson"] == {"pass": 1, "goal": 16}
    assert extracted["_formationIdNameMappings"] == {"2": "442"}


def test_scraper_builds_match_url() -> None:
    """Checks that `WhoScoredScraper.build_match_url` builds `/matches/<id>/live/`."""
    assert (
        WhoScoredScraper.build_match_url(1729376)
        == "https://www.whoscored.com/matches/1729376/live/"
    )
    assert (
        WhoScoredScraper.build_match_url(1729401)
        == "https://www.whoscored.com/matches/1729401/live/"
    )


def test_scraper_detects_unsaved_page_args() -> None:
    """Checks that any new `require.config.params['args']` key is flagged as unsaved."""
    page_args = [
        {"key": "matchCentreData", "type": "object", "size": 20, "preview": "{...}"},
        {"key": "matchCentreEventTypeJson", "type": "object", "size": 50, "preview": "{...}"},
        {"key": "formationIdNameMappings", "type": "object", "size": 25, "preview": "{...}"},
        {"key": "newWhoScoredWidgetData", "type": "object", "size": 5, "preview": "{...}"},
    ]
    unsaved = WhoScoredScraper.find_unsaved_page_args(page_args)
    assert [u["key"] for u in unsaved] == ["newWhoScoredWidgetData"]


def test_scraper_builds_chrome_options() -> None:
    """Checks Chrome options, headless flag, and custom user-agent configuration."""
    visible_opts = WhoScoredScraper(headless=False)._build_chrome_options()
    assert visible_opts.binary_location == ""
    assert visible_opts.page_load_strategy == "normal"
    assert "--headless=new" not in visible_opts.arguments
    assert "--disable-blink-features=AutomationControlled" in visible_opts.arguments
    assert f"user-agent={WhoScoredScraper.DEFAULT_USER_AGENT}" in visible_opts.arguments
    assert "--disable-infobars" in visible_opts.arguments
    assert "--start-maximized" in visible_opts.arguments
    assert visible_opts.experimental_options["excludeSwitches"] == ["enable-automation"]
    assert visible_opts.experimental_options["useAutomationExtension"] is False

    headless_opts = WhoScoredScraper(
        headless=True,
        user_agent="CustomAgent/1.0",
    )._build_chrome_options()
    assert "--headless=new" in headless_opts.arguments
    assert "user-agent=CustomAgent/1.0" in headless_opts.arguments


def test_exporter_find_cached_raw_json_exact_match_id(tmp_path: Path) -> None:
    """Checks that cached JSON lookup matches the exact match ID without prefix collisions."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    named_file = raw_dir / "match_1729376_Man_Utd_vs_Liverpool_raw.json"
    named_file.write_text("{}", encoding="utf-8")

    exporter = MatchDataExporter(output_dir=tmp_path / "output", raw_dir=raw_dir)
    assert exporter.find_cached_raw_json(1729376) == named_file
    assert exporter.find_cached_raw_json(1729) is None

    bare_file = raw_dir / "match_42_raw.json"
    bare_file.write_text("{}", encoding="utf-8")
    assert exporter.find_cached_raw_json(42) == bare_file
    assert exporter.find_cached_raw_json(4) is None


def test_exporter_has_exported_csv_and_skip_existing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks exact metadata CSV detection and that skip_existing bypasses exported matches."""
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "output"
    output_dir.mkdir(parents=True)
    (output_dir / "match_1729376_Home_vs_Away_metadata.csv").write_text(
        "match_id\n",
        encoding="utf-8",
    )
    (output_dir / "match_42_metadata.csv").write_text("match_id\n", encoding="utf-8")

    exporter = MatchDataExporter(output_dir=output_dir, raw_dir=raw_dir)
    assert exporter.has_exported_csv(1729376) is True
    assert exporter.has_exported_csv(1729) is False
    assert exporter.has_exported_csv(42) is True
    assert exporter.has_exported_csv(4) is False

    scraped_ids: list[int] = []

    class RecordingScraper:
        def __init__(self, headless: bool = False, cdp_url: str | None = None) -> None:
            self.headless = headless
            self.cdp_url = cdp_url

        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

        def scrape_match(self, match_id: int) -> dict[str, object]:
            scraped_ids.append(match_id)
            return {
                "matchId": match_id,
                "score": "1 : 0",
                "home": {"name": "Home"},
                "away": {"name": "Away"},
            }

    monkeypatch.setattr("src.main.WhoScoredScraper", RecordingScraper)

    results = run_pipeline(
        match_ids=[1729376, 999],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
        skip_existing=True,
    )
    assert scraped_ids == [999]
    assert [ds.match_id for ds, _ in results] == [999]


def test_format_leagues_table_and_find_exported_ids(tmp_path: Path) -> None:
    """Formats aligned league table with scraped/total counts and parses exported metadata IDs."""
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    (output_dir / "match_101_A_vs_B_metadata.csv").write_text("match_id\n", encoding="utf-8")
    (output_dir / "match_202_metadata.csv").write_text("match_id\n", encoding="utf-8")
    (output_dir / "not_a_match.csv").write_text("match_id\n", encoding="utf-8")

    exported = _find_exported_match_ids(output_dir)
    assert exported == {101, 202}
    assert _find_exported_match_ids(tmp_path / "missing") == set()

    sample = {
        "League A": {"2023/24": [101, 102], "2024/25": [103]},
        "League B": {"2024/25": [202]},
    }
    table = format_leagues_table(sample, scraped_ids=exported)
    assert "League" in table
    assert "Scraped" in table
    assert "Total" in table
    assert "2023/24: 2, 2024/25: 1" in table
    assert "TOTAL (2 leagues)" in table

    table_no_scraped = format_leagues_table(sample)
    assert "Scraped" not in table_no_scraped
    assert "TOTAL (2 leagues)" in table_no_scraped
    assert format_leagues_table({}) == "No leagues configured in match_ids.json."


def test_main_run_pipeline_skips_chrome_when_all_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that `run_pipeline` skips launching Chrome when all IDs are cached."""
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "output"
    exporter = MatchDataExporter(output_dir=output_dir, raw_dir=raw_dir)
    exporter.save_raw_json(
        {"matchId": 101, "score": "1 : 0", "home": {"name": "A"}, "away": {"name": "B"}},
    )

    class FailingScraper:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pytest.fail("WhoScoredScraper should not be started when all match IDs are cached")

        def __enter__(self) -> Self:
            pytest.fail("WhoScoredScraper should not be entered when all match IDs are cached")

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

    monkeypatch.setattr("src.main.WhoScoredScraper", FailingScraper)

    results = run_pipeline(
        match_ids=[101],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
    )
    assert len(results) == 1
    assert results[0][0].match_id == 101


def test_main_run_pipeline_scrapes_only_uncached_sublist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that `run_pipeline` only scrapes match IDs missing from the JSON cache."""
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "output"
    exporter = MatchDataExporter(output_dir=output_dir, raw_dir=raw_dir)
    for cached_id in (101, 103):
        exporter.save_raw_json(
            {
                "matchId": cached_id,
                "score": "1 : 0",
                "home": {"name": "Home"},
                "away": {"name": "Away"},
            },
        )

    scraped_ids: list[int] = []
    enter_calls = 0

    class RecordingScraper:
        def __init__(self, headless: bool = False, cdp_url: str | None = None) -> None:
            self.headless = headless
            self.cdp_url = cdp_url

        def __enter__(self) -> Self:
            nonlocal enter_calls
            enter_calls += 1
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

        def scrape_match(self, match_id: int) -> dict[str, object]:
            scraped_ids.append(match_id)
            return {
                "matchId": match_id,
                "score": "2 : 1",
                "home": {"name": "Home"},
                "away": {"name": "Away"},
            }

    monkeypatch.setattr("src.main.WhoScoredScraper", RecordingScraper)

    results = run_pipeline(
        match_ids=[101, 102, 103, 104],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
    )
    assert enter_calls == 1
    assert scraped_ids == [102, 104]
    assert {ds.match_id for ds, _ in results} == {101, 102, 103, 104}

    scraped_ids.clear()
    run_pipeline(
        match_ids=[101, 102],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
        force_scrape=True,
    )
    assert scraped_ids == [101, 102]


def test_main_run_pipeline_respects_delay_seconds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks that `delay_seconds` sleeps only between consecutive scraped matches."""
    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "output"
    sleep_calls: list[float] = []

    class RecordingScraper:
        def __init__(self, headless: bool = False, cdp_url: str | None = None) -> None:
            self.headless = headless
            self.cdp_url = cdp_url

        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

        def scrape_match(self, match_id: int) -> dict[str, object]:
            return {
                "matchId": match_id,
                "score": "1 : 0",
                "home": {"name": "Home"},
                "away": {"name": "Away"},
            }

    monkeypatch.setattr("src.main.WhoScoredScraper", RecordingScraper)
    monkeypatch.setattr("src.main.sleep", sleep_calls.append)

    run_pipeline(
        match_ids=[101, 102, 103],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
        delay_seconds=2.5,
    )
    assert sleep_calls == [2.5, 2.5]

    sleep_calls.clear()
    run_pipeline(
        match_ids=[104, 105],
        output_dir=output_dir,
        raw_dir=raw_dir,
        export_combined=False,
        delay_seconds=0.0,
    )
    assert sleep_calls == []

    with pytest.raises(ValueError, match="non-negative"):
        run_pipeline(
            match_ids=[106],
            output_dir=output_dir,
            raw_dir=raw_dir,
            export_combined=False,
            delay_seconds=-1.0,
        )


def test_exporter_raw_json_overwrite_and_reuse(tmp_path: Path) -> None:
    """Checks raw JSON overwrite behavior and redundant write skipping.

    Verifies `save_raw_json(overwrite=True)` updates existing files and
    `export_all(raw_json_path=...)` avoids rewriting JSON.
    """
    exporter = MatchDataExporter(output_dir=tmp_path / "output", raw_dir=tmp_path / "raw")
    payload_v1 = {"matchId": 101, "score": "1 : 0", "home": {"name": "A"}, "away": {"name": "B"}}
    payload_v2 = {"matchId": 101, "score": "2 : 1", "home": {"name": "A"}, "away": {"name": "B"}}

    raw_path = exporter.save_raw_json(payload_v1)
    assert exporter.load_raw_json(raw_path)["score"] == "1 : 0"

    exporter.save_raw_json(payload_v2, overwrite=False)
    assert exporter.load_raw_json(raw_path)["score"] == "1 : 0"

    exporter.save_raw_json(payload_v2, overwrite=True)
    assert exporter.load_raw_json(raw_path)["score"] == "2 : 1"

    dataset = parse_match(payload_v2)
    existing_path = tmp_path / "custom_raw.json"
    exported = exporter.export_all(payload_v2, dataset, raw_json_path=existing_path)
    assert exported.raw_json_path == existing_path
    assert not existing_path.exists()


@pytest.mark.skipif(not RAW_FILES, reason=f"No raw JSON files in {RAW_DIR}")
def test_exporter_round_trip_csv(tmp_path: Path) -> None:
    """Checks CSV export round-trip preserves row counts and column schemas."""
    raw = json.loads(RAW_FILES[0].read_text(encoding="utf-8"))
    dataset = parse_match(raw)
    exporter = MatchDataExporter(output_dir=tmp_path / "output", raw_dir=tmp_path / "raw")
    exported = exporter.export_all(raw, dataset)

    non_empty_tables = {name: df for name, df in dataset.tables().items() if not df.empty}
    assert set(exported.csv_files.keys()) == set(non_empty_tables.keys())

    for name, df in non_empty_tables.items():
        csv_df = pd.read_csv(exported.csv_files[name])
        assert list(csv_df.columns) == list(df.columns)
        assert len(csv_df) == len(df)


@pytest.mark.skipif(len(RAW_FILES) < 2, reason=f"Need at least 2 raw JSON files in {RAW_DIR}")
def test_exporter_combined_catalog_and_tables(tmp_path: Path) -> None:
    """Checks combined export writes joined CSVs to `output/combined/`."""
    datasets = [parse_match(json.loads(f.read_text(encoding="utf-8"))) for f in RAW_FILES[:2]]
    exporter = MatchDataExporter(output_dir=tmp_path / "output", raw_dir=tmp_path / "raw")
    combined_ds, exported = exporter.export_combined(datasets)

    assert exporter.combined_dir == tmp_path / "output" / "combined"

    non_empty_tables = {name: df for name, df in combined_ds.tables().items() if not df.empty}
    assert set(exported.csv_files.keys()) == set(non_empty_tables.keys())

    for name, df in non_empty_tables.items():
        csv_path = exported.csv_files[name]
        assert csv_path.parent == exporter.combined_dir
        assert csv_path.name == f"combined_{name}.csv"
        csv_df = pd.read_csv(csv_path)
        assert len(csv_df) == len(df)

    expected_events = sum(len(ds.events_df) for ds in datasets)
    assert len(combined_ds.events_df) == expected_events
    assert len(combined_ds.metadata_df) == 2


def test_scraper_select_cdp_page_priority() -> None:
    """Checks CDP tab selection prefers WhoScored, then first tab, then new_page()."""

    class FakePage:
        def __init__(self, url: str) -> None:
            self.url = url

    class FakeContext:
        def __init__(self, pages: list[FakePage]) -> None:
            self.pages = pages
            self.created: FakePage | None = None

        def new_page(self) -> FakePage:
            self.created = FakePage("about:blank")
            return self.created

    class FakeBrowser:
        def __init__(self, contexts: list[FakeContext]) -> None:
            self.contexts = contexts

    other_page = FakePage("https://example.com/")
    ws_page = FakePage("https://www.whoscored.com/matches/123/live/")
    assert (
        WhoScoredScraper._select_cdp_page(
            FakeBrowser([FakeContext([other_page, ws_page])]),
        )
        is ws_page
    )
    assert (
        WhoScoredScraper._select_cdp_page(
            FakeBrowser([FakeContext([other_page])]),
        )
        is other_page
    )

    empty_ctx = FakeContext([])
    created_page = WhoScoredScraper._select_cdp_page(FakeBrowser([empty_ctx]))
    assert created_page is empty_ctx.created

    with pytest.raises(WhoScoredScraperError, match="No browser context"):
        WhoScoredScraper._select_cdp_page(FakeBrowser([]))


def test_scraper_cdp_mode_js_and_html_fallback() -> None:
    """Checks CDP scraping via JS extraction, HTML fallback, and clean disconnect."""

    class FakePage:
        def __init__(self, eval_result: object, html: str = "") -> None:
            self.url = "https://www.whoscored.com/"
            self._eval_result = eval_result
            self._html = html
            self.navigated: list[str] = []

        def goto(self, url: str, wait_until: str, timeout: int) -> None:
            assert wait_until == "domcontentloaded"
            assert timeout > 0
            self.navigated.append(url)

        def evaluate(self, script: str, saved_keys: list[str]) -> object:
            assert "savedKeys" in script
            assert "matchCentreData" in saved_keys
            return self._eval_result

        def content(self) -> str:
            return self._html

    class FakeBrowser:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakePlaywright:
        def __init__(self) -> None:
            self.stopped = False

        def stop(self) -> None:
            self.stopped = True

    # Primary JS extraction path
    scraper = WhoScoredScraper(
        cdp_url="http://127.0.0.1:9222",
        timeout_seconds=1,
        poll_interval=0.0,
    )
    js_page = FakePage(
        {
            "savedArgs": {
                "matchCentreData": {"score": "1 : 0", "events": [{"id": 1}]},
                "matchCentreEventTypeJson": {"pass": 1},
                "formationIdNameMappings": {"2": "442"},
            },
            "pageArgs": [
                {"key": "matchCentreData", "type": "object", "size": 2, "preview": "{...}"},
            ],
        },
    )
    browser = FakeBrowser()
    pw = FakePlaywright()
    scraper._cdp_page = js_page
    scraper._cdp_browser = browser
    scraper._playwright = pw

    data = scraper.scrape_match(12345)
    assert js_page.navigated == ["https://www.whoscored.com/matches/12345/live/"]
    assert data["matchId"] == 12345
    assert data["_matchCentreEventTypeJson"] == {"pass": 1}
    assert data["_formationIdNameMappings"] == {"2": "442"}

    # HTML fallback path when JS extraction returns None
    html = (
        '<script>require.config.params["args"] = {'
        'matchCentreData: {"score": "2 : 2", "events": []},'
        'matchCentreEventTypeJson: {"goal": 16},'
        'formationIdNameMappings: {"1": "433"}};</script>'
    )
    scraper._cdp_page = FakePage(None, html=html)
    fallback_data = scraper.scrape_match(67890)
    assert fallback_data["matchId"] == 67890
    assert fallback_data["score"] == "2 : 2"
    assert fallback_data["_matchCentreEventTypeJson"] == {"goal": 16}

    scraper.close()
    assert browser.closed is True
    assert pw.stopped is True
    assert scraper._cdp_page is None
    assert scraper._cdp_browser is None
    assert scraper._playwright is None


def test_main_cli_and_pipeline_cdp_url(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Checks `--cdp-url` CLI parsing defaults and forwarding into `WhoScoredScraper`."""
    assert parse_cli_args([]).cdp_url is None
    assert parse_cli_args(["--cdp-url"]).cdp_url == WhoScoredScraper.DEFAULT_CDP_URL
    assert parse_cli_args(["--cdp-url", "http://127.0.0.1:9333"]).cdp_url == (
        "http://127.0.0.1:9333"
    )

    seen_cdp_urls: list[str | None] = []

    class RecordingScraper:
        def __init__(self, headless: bool = False, cdp_url: str | None = None) -> None:
            seen_cdp_urls.append(cdp_url)

        def __enter__(self) -> Self:
            return self

        def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
            pass

        def scrape_match(self, match_id: int) -> dict[str, object]:
            return {
                "matchId": match_id,
                "score": "0 : 0",
                "home": {"name": "Home"},
                "away": {"name": "Away"},
            }

    monkeypatch.setattr("src.main.WhoScoredScraper", RecordingScraper)
    run_pipeline(
        match_ids=[101],
        output_dir=tmp_path / "output",
        raw_dir=tmp_path / "raw",
        export_combined=False,
        cdp_url="http://127.0.0.1:9333",
    )
    assert seen_cdp_urls == ["http://127.0.0.1:9333"]

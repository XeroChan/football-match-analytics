"""Tests for unified Rich logging and progress bar utilities and integrations."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import pytest

from src import logging_utils
from src.elo_fetcher import build_match_elo_table, parse_club_history_html, parse_ranking_html
from src.lstm_config import DataConfig, LSTMConfig, PathsConfig
from src.lstm_data import load_or_build_dataset, prepare_lstm_dataset
from src.main import parse_cli_args as parse_main_cli_args
from src.predict_live import parse_cli_args as parse_predict_cli_args

SAMPLE_RANKING_HTML = """
<table>
<tr><td class="l"><a href="/ENG"></a> <span class="min481"><small>1</small></span>
<a href="/Liverpool"><span class="NonAst">LIV</span><span class="Ast">Liverpool</span></a>
</td><td class="r">1985</td></tr>
<tr><td class="l"><a href="/ENG"></a> <span class="min481"><small>2</small></span>
<a href="/Arsenal"><span class="NonAst">ARS</span><span class="Ast">Arsenal</span></a>
</td><td class="r">1960</td></tr>
</table>
"""

SAMPLE_CLUB_HTML = """
<script>
const spec = {"datasets": {"ts": [
  {"Date": "2024-03-09T00:00:00", "Elo": 1950.0, "Golo": 1.1, "segment_id": 0}
]}};
</script>
"""


@pytest.fixture(autouse=True)
def _restore_logging_state() -> object:
    """Restore root logger level, handlers, and quiet mode after each test."""
    root = logging.getLogger()
    orig_level = root.level
    orig_handlers = list(root.handlers)
    orig_quiet = logging_utils._QUIET_MODE
    yield
    logging_utils._QUIET_MODE = orig_quiet
    root.setLevel(orig_level)
    for h in list(root.handlers):
        if h not in orig_handlers:
            root.removeHandler(h)
    for h in orig_handlers:
        if h not in root.handlers:
            root.addHandler(h)


def test_setup_logging_levels_idempotent_and_preserves_caplog(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verifies level resolution, handler deduplication, and caplog preservation."""
    root = logging_utils.setup_logging(level="INFO")
    assert root.level == logging.INFO
    assert logging_utils.is_progress_enabled() is True

    managed = [h for h in root.handlers if getattr(h, "_fma_logging_handler", False)]
    assert len(managed) == 1

    # Re-calling must replace the managed handler instead of duplicating it.
    logging_utils.setup_logging(verbose=True)
    assert root.level == logging.DEBUG
    managed_after = [h for h in root.handlers if getattr(h, "_fma_logging_handler", False)]
    assert len(managed_after) == 1

    logging_utils.setup_logging(quiet=True)
    assert root.level == logging.WARNING
    assert logging_utils.is_progress_enabled() is False

    # caplog must continue capturing records emitted through standard logging.
    with caplog.at_level(logging.INFO, logger="test.unified"):
        logging.getLogger("test.unified").info("hello unified logging")
    assert "hello unified logging" in caplog.text

    with pytest.raises(ValueError, match="Unknown logging level"):
        logging_utils.setup_logging(level="NOT_A_LEVEL")


def test_add_logging_args_and_cli_parsers() -> None:
    """Verifies mutually exclusive -v/-q flags on shared helper and CLI parsers."""
    parser = argparse.ArgumentParser()
    logging_utils.add_logging_args(parser)

    assert parser.parse_args([]).verbose is False
    assert parser.parse_args([]).quiet is False
    assert parser.parse_args(["-v"]).verbose is True
    assert parser.parse_args(["--quiet"]).quiet is True

    with pytest.raises(SystemExit):
        parser.parse_args(["-v", "-q"])

    assert parse_main_cli_args(["-q"]).quiet is True
    assert parse_main_cli_args(["--verbose"]).verbose is True
    assert parse_predict_cli_args(["-j", "a.json", "-q"]).quiet is True
    assert parse_predict_cli_args(["-j", "a.json", "-v"]).verbose is True


def test_progress_helpers_determinate_indeterminate_and_disabled() -> None:
    """Verifies progress_task, track_progress, and quiet/disabled behavior."""
    with logging_utils.create_progress(disable=True) as progress:
        with logging_utils.progress_task(progress, "Spinner step"):
            pass
        with logging_utils.progress_task(progress, "Counted step", total=3) as task_id:
            progress.advance(task_id, 1)
        tasks = {t.description: t for t in progress.tasks}
        assert tasks["Spinner step"].completed == 1
        assert tasks["Spinner step"].total == 1
        assert tasks["Counted step"].completed == 3
        assert tasks["Counted step"].total == 3

    items = list(logging_utils.track_progress([10, 20, 30], description="Items", disable=True))
    assert items == [10, 20, 30]

    logging_utils.setup_logging(quiet=True)
    assert logging_utils.create_progress(disable=False).disable is True


def _write_synthetic_lstm_csvs(data_dir: Path, n_matches: int = 3) -> None:
    """Create minimal valid per-match CSV tables for LSTM dataset smoke testing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for mid in range(1, n_matches + 1):
        home_id, away_id = mid * 10 + 1, mid * 10 + 2
        pd.DataFrame(
            [
                {
                    "match_id": mid,
                    "start_date": "2024-03-10T15:00:00",
                    "home_team_id": home_id,
                    "away_team_id": away_id,
                    "home_team_name": f"Home{mid}",
                    "away_team_name": f"Away{mid}",
                    "home_country_name": "England",
                    "away_country_name": "England",
                },
            ],
        ).to_csv(data_dir / f"match_{mid}_metadata.csv", index=False)

        events = []
        for minute in range(12):
            for tid in (home_id, away_id):
                events.append(
                    {
                        "match_id": mid,
                        "period_value": 1,
                        "team_id": tid,
                        "expanded_minute": minute,
                        "event_type": "Pass",
                        "outcome_type": "Successful",
                        "is_touch": True,
                        "is_shot": False,
                        "is_goal": bool(minute == 10 and tid == home_id),
                        "is_own_goal": False,
                        "is_big_chance": False,
                        "is_key_pass": False,
                        "is_penalty": False,
                        "is_red_card": False,
                        "is_second_yellow_card": False,
                        "body_part": "RightFoot",
                        "x": 50.0,
                        "y": 50.0,
                        "end_x": 55.0,
                        "end_y": 50.0,
                    },
                )
        pd.DataFrame(events).to_csv(data_dir / f"match_{mid}_events.csv", index=False)

        stats = [
            {
                "match_id": mid,
                "team_id": tid,
                "stat_name": "possession",
                "minute": minute,
                "value": 5.0,
            }
            for minute in range(12)
            for tid in (home_id, away_id)
        ]
        pd.DataFrame(stats).to_csv(data_dir / f"match_{mid}_team_stats.csv", index=False)


def test_lstm_data_logging_and_progress_smoke(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Smoke-tests prepare_lstm_dataset and load_or_build_dataset with logging & progress."""
    data_dir = tmp_path / "output"
    dataset_path = tmp_path / "lstm_dataset.npz"
    _write_synthetic_lstm_csvs(data_dir, n_matches=3)

    cfg = LSTMConfig(
        data=DataConfig(
            val_ratio=0.33,
            test_ratio=0.33,
            horizon_minutes=2,
            sequence_length=3,
            use_all_matches=True,
            seed=42,
        ),
        paths=PathsConfig(
            data_dir=str(data_dir),
            dataset_path=str(dataset_path),
            elo_path=str(data_dir / "match_elo.csv"),
        ),
    )

    with caplog.at_level(logging.INFO, logger="src.lstm_data"):
        bundle = prepare_lstm_dataset(data_dir=data_dir, config=cfg, show_progress=True)
        assert bundle.num_source_matches == 3

        rebuilt = load_or_build_dataset(config=cfg, project_root=tmp_path, show_progress=True)
        assert rebuilt.num_source_matches == 3

        reloaded = load_or_build_dataset(config=cfg, project_root=tmp_path, show_progress=True)
        assert reloaded.num_source_matches == 3

    assert "Rebuilt and saved bundle" in caplog.text
    assert "Loaded up-to-date bundle" in caplog.text


def test_elo_fetcher_logging_and_progress_smoke(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Smoke-tests build_match_elo_table with unified logging and progress bars."""
    data_dir = tmp_path / "output"
    cache_dir = tmp_path / "elo_cache"
    clubs_dir = cache_dir / "clubs"
    clubs_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(
        [
            {
                "match_id": 101,
                "start_date": "2024-03-10T15:00:00",
                "home_team_id": 1,
                "away_team_id": 2,
                "home_team_name": "Liverpool",
                "away_team_name": "Arsenal",
                "home_country_name": "England",
                "away_country_name": "England",
            },
        ],
    ).to_csv(data_dir / "match_101_metadata.csv", index=False)

    parse_ranking_html(SAMPLE_RANKING_HTML).to_csv(
        cache_dir / "club_directory.csv",
        index=False,
    )
    hist_df = parse_club_history_html(SAMPLE_CLUB_HTML)
    hist_df.to_csv(clubs_dir / "Liverpool.csv", index=False)
    hist_df.to_csv(clubs_dir / "Arsenal.csv", index=False)

    with caplog.at_level(logging.INFO, logger="src.elo_fetcher"):
        out_df = build_match_elo_table(
            data_dir=data_dir,
            output_path=data_dir / "match_elo.csv",
            cache_dir=cache_dir,
            allow_network=False,
            show_progress=True,
        )

    assert len(out_df) == 1
    assert "Matched 2 unique ClubElo clubs" in caplog.text
    assert "1/1 matches with both Elo (100.0%)" in caplog.text

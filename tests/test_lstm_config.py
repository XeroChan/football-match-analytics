"""Tests for central LSTM configuration loading, validation, and smart dataset caching."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import pytest

from src.lstm_config import load_lstm_config
from src.lstm_data import load_or_build_dataset


def _write_synthetic_match(data_dir: Path, match_id: int) -> None:
    """Write minimal valid per-match events, team_stats, and metadata CSVs."""
    home_id = match_id * 10 + 1
    away_id = match_id * 10 + 2

    events_rows = []
    stats_rows = []
    for minute in range(16):
        is_goal = minute == 12
        events_rows.append(
            {
                "match_id": match_id,
                "period_value": 1,
                "team_id": home_id if minute % 2 == 0 else away_id,
                "expanded_minute": minute,
                "event_type": "Pass",
                "outcome_type": "Successful",
                "is_touch": True,
                "is_shot": is_goal,
                "is_goal": is_goal,
                "is_own_goal": False,
                "is_big_chance": False,
                "is_key_pass": False,
                "is_penalty": False,
                "is_red_card": False,
                "is_second_yellow_card": False,
                "body_part": "RightFoot",
                "x": 85.0 if minute % 2 == 0 else 40.0,
                "y": 50.0,
                "end_x": 88.0 if minute % 2 == 0 else 45.0,
                "end_y": 50.0,
            },
        )
        stats_rows.extend(
            [
                {
                    "match_id": match_id,
                    "team_id": home_id,
                    "stat_name": "possession",
                    "minute": minute,
                    "value": 3,
                },
                {
                    "match_id": match_id,
                    "team_id": away_id,
                    "stat_name": "clearances",
                    "minute": minute,
                    "value": 1,
                },
            ],
        )

    metadata_df = pd.DataFrame(
        [
            {
                "match_id": match_id,
                "home_team_id": home_id,
                "away_team_id": away_id,
                "home_team_name": f"Home_{match_id}",
                "away_team_name": f"Away_{match_id}",
            },
        ],
    )
    pd.DataFrame(events_rows).to_csv(data_dir / f"match_{match_id}_events.csv", index=False)
    pd.DataFrame(stats_rows).to_csv(data_dir / f"match_{match_id}_team_stats.csv", index=False)
    metadata_df.to_csv(data_dir / f"match_{match_id}_metadata.csv", index=False)


def _write_test_yaml(
    cfg_path: Path,
    *,
    data_dir: Path,
    dataset_path: Path,
    val_ratio: float,
    test_ratio: float,
) -> None:
    """Write a complete test YAML config pointing to temporary test directories."""
    cfg_path.write_text(
        f"""
experiment:
  name: test_exp
  use_multitask: true
  aux_loss_weight: 0.3

data:
  val_ratio: {val_ratio}
  test_ratio: {test_ratio}
  horizon_minutes: 3
  sequence_length: 4
  use_all_matches: true
  use_npz_cache: true
  seed: 42
  high_xg_threshold: 0.15
  train_stride: 1

model:
  hidden_size: 16
  num_layers: 1
  dropout: 0.5
  use_residual_skip: true
  mlp_hidden_size: 16

training:
  batch_size: 32
  epochs: 2
  learning_rate: 0.001
  weight_decay: 0.01
  early_stopping_patience: 2
  pos_weight_scale: 1.0
  grad_clip: 1.0
  num_workers: 0

evaluation:
  n_replay_matches: 2
  alert_top_percent: 20

paths:
  data_dir: "{data_dir.as_posix()}"
  dataset_path: "{dataset_path.as_posix()}"
  model_path: "models/LSTM/lstm_goal_predictor.pt"
  metrics_dir: "models/LSTM/metrics"
  elo_path: "output/match_elo.csv"
""".strip(),
        encoding="utf-8",
    )


def test_load_default_lstm_config_matches_repo_yaml() -> None:
    """Repository config/lstm_config.yaml loads with 80/10/10 split and Two-Branch defaults."""
    cfg = load_lstm_config()

    assert cfg.config_path is not None
    assert cfg.config_path.name == "lstm_config.yaml"
    assert cfg.val_ratio == pytest.approx(0.10)
    assert cfg.test_ratio == pytest.approx(0.10)
    assert cfg.train_ratio == pytest.approx(0.80)
    assert cfg.horizon_minutes == 10
    assert cfg.sequence_length == 10
    assert cfg.experiment.use_multitask is True
    assert cfg.model.use_residual_skip is True
    assert cfg.model.hidden_size == 16
    assert cfg.model.mlp_hidden_size == 0


def test_load_lstm_config_rejects_invalid_splits_unknown_keys_and_supports_toml(
    tmp_path: Path,
) -> None:
    """Validation rejects split sums >= 1.0 or unknown keys, and still parses legacy TOML."""
    bad_split = tmp_path / "bad_split.yaml"
    bad_split.write_text("data:\n  val_ratio: 0.6\n  test_ratio: 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val_ratio"):
        load_lstm_config(bad_split)

    unknown_key = tmp_path / "unknown.yaml"
    unknown_key.write_text("data:\n  unknown_option: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_lstm_config(unknown_key)

    legacy_toml = tmp_path / "legacy.toml"
    legacy_toml.write_text("[data]\nval_ratio = 0.12\ntest_ratio = 0.12\n", encoding="utf-8")
    toml_cfg = load_lstm_config(legacy_toml)
    assert toml_cfg.val_ratio == pytest.approx(0.12)

    with pytest.raises(FileNotFoundError):
        load_lstm_config(tmp_path / "missing.yaml")


def test_load_or_build_dataset_rebuilds_on_ratio_or_match_count_change(tmp_path: Path) -> None:
    """Smart cache reuses matching .npz and auto-rebuilds when split ratios or matches change."""
    data_dir = tmp_path / "output"
    data_dir.mkdir(parents=True, exist_ok=True)
    for match_id in range(1, 11):
        _write_synthetic_match(data_dir, match_id)

    dataset_path = tmp_path / "cache" / "lstm_dataset.npz"
    cfg_path = tmp_path / "lstm_config.yaml"
    _write_test_yaml(
        cfg_path,
        data_dir=data_dir,
        dataset_path=dataset_path,
        val_ratio=0.20,
        test_ratio=0.20,
    )

    bundle_initial = load_or_build_dataset(cfg_path, project_root=tmp_path)
    assert dataset_path.exists()
    assert bundle_initial.val_ratio == pytest.approx(0.20)
    assert bundle_initial.test_ratio == pytest.approx(0.20)
    assert bundle_initial.num_source_matches == 10
    assert bundle_initial.train.meta["match_id"].nunique() == 6
    assert bundle_initial.val.meta["match_id"].nunique() == 2
    assert bundle_initial.test.meta["match_id"].nunique() == 2

    first_mtime_ns = dataset_path.stat().st_mtime_ns
    bundle_cached = load_or_build_dataset(cfg_path, project_root=tmp_path)
    assert dataset_path.stat().st_mtime_ns == first_mtime_ns
    assert bundle_cached.train.meta["match_id"].nunique() == 6

    time.sleep(0.02)
    _write_test_yaml(
        cfg_path,
        data_dir=data_dir,
        dataset_path=dataset_path,
        val_ratio=0.10,
        test_ratio=0.10,
    )
    bundle_resplit = load_or_build_dataset(cfg_path, project_root=tmp_path)
    assert dataset_path.stat().st_mtime_ns > first_mtime_ns
    assert bundle_resplit.val_ratio == pytest.approx(0.10)
    assert bundle_resplit.test_ratio == pytest.approx(0.10)
    assert bundle_resplit.train.meta["match_id"].nunique() == 8
    assert bundle_resplit.val.meta["match_id"].nunique() == 1
    assert bundle_resplit.test.meta["match_id"].nunique() == 1

    resplit_mtime_ns = dataset_path.stat().st_mtime_ns
    time.sleep(0.02)
    _write_synthetic_match(data_dir, 11)
    bundle_more_matches = load_or_build_dataset(cfg_path, project_root=tmp_path)
    assert dataset_path.stat().st_mtime_ns > resplit_mtime_ns
    assert bundle_more_matches.num_source_matches == 11
    assert bundle_more_matches.train.meta["match_id"].nunique() == 9
    assert bundle_more_matches.val.meta["match_id"].nunique() == 1
    assert bundle_more_matches.test.meta["match_id"].nunique() == 1

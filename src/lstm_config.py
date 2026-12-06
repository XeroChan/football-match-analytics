"""Central typed configuration loader for the LSTM pipeline."""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_REL_PATH = Path("config/lstm_config.yaml")
FALLBACK_TOML_REL_PATH = Path("config/lstm_config.toml")


@dataclass(frozen=True)
class ExperimentConfig:
    """Experiment-level settings for multi-task training and tracking."""

    name: str = "multitask_res_lstm"
    use_multitask: bool = True
    aux_loss_weight: float = 0.3

    def validate(self) -> None:
        """Validate experiment parameters."""
        if not self.name.strip():
            raise ValueError("experiment.name must be a non-empty string.")
        if self.aux_loss_weight < 0.0:
            raise ValueError(f"experiment.aux_loss_weight must be >= 0, got {self.aux_loss_weight}")


@dataclass(frozen=True)
class DataConfig:
    """Dataset splitting, temporal window, and causal label parameters."""

    val_ratio: float = 0.10
    test_ratio: float = 0.10
    horizon_minutes: int = 10
    sequence_length: int = 10
    use_all_matches: bool = True
    use_npz_cache: bool = True
    seed: int = 42
    high_xg_threshold: float = 0.15
    train_stride: int = 2

    @property
    def train_ratio(self) -> float:
        """Return the implied training split fraction."""
        return 1.0 - self.val_ratio - self.test_ratio

    def validate(self) -> None:
        """Validate data split and window settings."""
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError(f"data.val_ratio must be in (0, 1), got {self.val_ratio}")
        if not 0.0 < self.test_ratio < 1.0:
            raise ValueError(f"data.test_ratio must be in (0, 1), got {self.test_ratio}")
        if self.val_ratio + self.test_ratio >= 1.0:
            raise ValueError(
                "data.val_ratio + data.test_ratio must be < 1.0, "
                f"got {self.val_ratio + self.test_ratio:.4f}",
            )
        if self.horizon_minutes < 1:
            raise ValueError(f"data.horizon_minutes must be >= 1, got {self.horizon_minutes}")
        if self.sequence_length < 1:
            raise ValueError(f"data.sequence_length must be >= 1, got {self.sequence_length}")
        if not 0.0 < self.high_xg_threshold <= 1.0:
            raise ValueError(
                f"data.high_xg_threshold must be in (0, 1], got {self.high_xg_threshold}",
            )
        if self.train_stride < 1:
            raise ValueError(f"data.train_stride must be >= 1, got {self.train_stride}")


@dataclass(frozen=True)
class ModelConfig:
    """Neural network architecture hyperparameters."""

    hidden_size: int = 16
    num_layers: int = 1
    dropout: float = 0.5
    use_residual_skip: bool = True
    mlp_hidden_size: int = 0

    def validate(self) -> None:
        """Validate model architecture parameters."""
        if self.hidden_size < 1:
            raise ValueError(f"model.hidden_size must be >= 1, got {self.hidden_size}")
        if self.num_layers < 1:
            raise ValueError(f"model.num_layers must be >= 1, got {self.num_layers}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"model.dropout must be in [0, 1), got {self.dropout}")
        if self.mlp_hidden_size < 0:
            raise ValueError(
                f"model.mlp_hidden_size must be >= 0, got {self.mlp_hidden_size}",
            )


@dataclass(frozen=True)
class TrainingConfig:
    """Optimization, batching, and early-stopping parameters."""

    batch_size: int = 128
    epochs: int = 30
    learning_rate: float = 2e-4
    weight_decay: float = 0.05
    early_stopping_patience: int = 7
    pos_weight_scale: float = 1.0
    grad_clip: float = 1.0
    num_workers: int = 0

    def validate(self) -> None:
        """Validate training hyperparameters."""
        if self.batch_size < 1:
            raise ValueError(f"training.batch_size must be >= 1, got {self.batch_size}")
        if self.epochs < 1:
            raise ValueError(f"training.epochs must be >= 1, got {self.epochs}")
        if self.learning_rate <= 0.0:
            raise ValueError(f"training.learning_rate must be > 0, got {self.learning_rate}")
        if self.weight_decay < 0.0:
            raise ValueError(f"training.weight_decay must be >= 0, got {self.weight_decay}")
        if self.early_stopping_patience < 1:
            raise ValueError(
                "training.early_stopping_patience must be >= 1, "
                f"got {self.early_stopping_patience}",
            )
        if self.pos_weight_scale <= 0.0:
            raise ValueError(
                f"training.pos_weight_scale must be > 0, got {self.pos_weight_scale}",
            )
        if self.grad_clip <= 0.0:
            raise ValueError(f"training.grad_clip must be > 0, got {self.grad_clip}")
        if self.num_workers < 0:
            raise ValueError(f"training.num_workers must be >= 0, got {self.num_workers}")


@dataclass(frozen=True)
class EvaluationConfig:
    """Alerting and live-replay backtest configuration."""

    n_replay_matches: int = 5
    alert_top_percent: int = 20

    def validate(self) -> None:
        """Validate evaluation parameters."""
        if self.n_replay_matches < 1:
            raise ValueError(
                f"evaluation.n_replay_matches must be >= 1, got {self.n_replay_matches}",
            )
        if not 1 <= self.alert_top_percent <= 99:
            raise ValueError(
                f"evaluation.alert_top_percent must be in [1, 99], got {self.alert_top_percent}",
            )


@dataclass(frozen=True)
class PathsConfig:
    """Default workspace-relative or absolute paths for data, checkpoints, and metrics."""

    data_dir: str = "output"
    dataset_path: str = "models/LSTM/datasets/lstm_dataset.npz"
    model_path: str = "models/LSTM/lstm_goal_predictor.pt"
    metrics_dir: str = "models/LSTM/metrics"
    elo_path: str = "output/match_elo.csv"

    def validate(self) -> None:
        """Validate that configured path strings are non-empty."""
        for attr in (
            "data_dir",
            "dataset_path",
            "model_path",
            "metrics_dir",
            "elo_path",
        ):
            value = getattr(self, attr)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"paths.{attr} must be a non-empty string.")


@dataclass(frozen=True)
class LSTMConfig:
    """Top-level configuration loaded from ``config/lstm_config.yaml`` (or ``.toml``)."""

    experiment: ExperimentConfig = field(default_factory=ExperimentConfig)
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    config_path: Path | None = None

    @property
    def val_ratio(self) -> float:
        """Validation match split fraction."""
        return self.data.val_ratio

    @property
    def test_ratio(self) -> float:
        """Test match split fraction."""
        return self.data.test_ratio

    @property
    def train_ratio(self) -> float:
        """Training match split fraction."""
        return self.data.train_ratio

    @property
    def horizon_minutes(self) -> int:
        """Future goal prediction horizon in minutes."""
        return self.data.horizon_minutes

    @property
    def sequence_length(self) -> int:
        """Lookback window length in minutes."""
        return self.data.sequence_length

    @property
    def use_all_matches(self) -> bool:
        """Whether to ingest all ``match_*.csv`` files instead of combined CSV only."""
        return self.data.use_all_matches

    @property
    def use_npz_cache(self) -> bool:
        """Whether to reuse a matching cached ``.npz`` bundle when up to date."""
        return self.data.use_npz_cache

    @property
    def seed(self) -> int:
        """Random seed used for reproducible match-level splitting."""
        return self.data.seed

    @property
    def high_xg_threshold(self) -> float:
        """Threshold defining high-xG shot auxiliary targets."""
        return self.data.high_xg_threshold

    @property
    def train_stride(self) -> int:
        """Subsampling stride applied to training sequences only."""
        return self.data.train_stride

    @property
    def data_dir(self) -> str:
        """Input CSV directory path string."""
        return self.paths.data_dir

    @property
    def dataset_path(self) -> str:
        """Prepared ``.npz`` dataset archive path string."""
        return self.paths.dataset_path

    @property
    def model_path(self) -> str:
        """Trained LSTM checkpoint path string."""
        return self.paths.model_path

    @property
    def metrics_dir(self) -> str:
        """Experiment metrics output directory path string."""
        return self.paths.metrics_dir

    @property
    def elo_path(self) -> str:
        """Pre-match team Elo ratings CSV path string."""
        return self.paths.elo_path

    def validate(self) -> None:
        """Validate every configuration section."""
        self.experiment.validate()
        self.data.validate()
        self.model.validate()
        self.training.validate()
        self.evaluation.validate()
        self.paths.validate()


def find_project_root(start: Path | None = None) -> Path:
    """Locate the repository root containing config files or ``pyproject.toml``."""
    anchor = (start or Path(__file__).resolve().parent).resolve()
    for parent in (anchor, *anchor.parents):
        if (
            (parent / DEFAULT_CONFIG_REL_PATH).exists()
            or (parent / FALLBACK_TOML_REL_PATH).exists()
            or (parent / "pyproject.toml").exists()
        ):
            return parent
    return Path.cwd().resolve()


def resolve_project_path(path_value: Path | str, project_root: Path | None = None) -> Path:
    """Resolve ``path_value`` against ``project_root`` when it is relative."""
    candidate = Path(path_value)
    if candidate.is_absolute():
        return candidate
    root = project_root.resolve() if project_root is not None else find_project_root()
    return (root / candidate).resolve()


def _section_dict(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    """Extract and type-check an optional config section mapping."""
    section = raw.get(key, {})
    if section is None:
        return {}
    if not isinstance(section, Mapping):
        raise TypeError(f"Config section [{key}] must be a mapping, got {type(section).__name__}")
    return dict(section)


def _build_section(cls: type[Any], raw: Mapping[str, Any], key: str) -> Any:
    """Instantiate a section dataclass from parsed fields, rejecting unknown keys."""
    values = _section_dict(raw, key)
    defaults = cls()
    unknown = set(values) - set(defaults.__dataclass_fields__)
    if unknown:
        unknown_list = ", ".join(sorted(unknown))
        raise ValueError(f"Unknown key(s) in [{key}]: {unknown_list}")
    return cls(**values)


def _parse_config_file(resolved: Path) -> Mapping[str, Any]:
    """Parse a YAML or TOML config file into a top-level mapping."""
    suffix = resolved.suffix.lower()
    if suffix == ".toml":
        with resolved.open("rb") as handle:
            parsed = tomllib.load(handle)
    elif suffix in {".yaml", ".yml"}:
        parsed_raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        parsed = {} if parsed_raw is None else parsed_raw
    else:
        raise ValueError(f"Unsupported config extension '{resolved.suffix}'. Use .yaml or .toml.")

    if not isinstance(parsed, Mapping):
        raise TypeError(f"Top-level config must be a mapping, got {type(parsed).__name__}")
    return parsed


def load_lstm_config(config_path: Path | str | None = None) -> LSTMConfig:
    """Load and validate ``LSTMConfig`` from a YAML (or TOML) config file.

    Args:
        config_path: Explicit path to a YAML/TOML config file. When ``None``, looks for
            ``config/lstm_config.yaml`` (falling back to ``config/lstm_config.toml`` or in-code
            defaults).

    Returns:
        Validated ``LSTMConfig`` instance.
    """
    if config_path is None:
        root = find_project_root()
        yaml_path = root / DEFAULT_CONFIG_REL_PATH
        toml_path = root / FALLBACK_TOML_REL_PATH
        if yaml_path.exists():
            resolved = yaml_path
        elif toml_path.exists():
            resolved = toml_path
        else:
            cfg = LSTMConfig()
            cfg.validate()
            return cfg
    else:
        resolved = Path(config_path)
        if not resolved.is_absolute():
            resolved = find_project_root() / resolved

    if not resolved.exists():
        raise FileNotFoundError(f"LSTM configuration file not found: {resolved}")

    raw = _parse_config_file(resolved)
    allowed_sections = {
        "experiment",
        "data",
        "model",
        "training",
        "evaluation",
        "paths",
    }
    unknown_sections = set(raw) - allowed_sections
    if unknown_sections:
        unknown_list = ", ".join(sorted(unknown_sections))
        raise ValueError(f"Unknown top-level config section(s): {unknown_list}")

    cfg = LSTMConfig(
        experiment=_build_section(ExperimentConfig, raw, "experiment"),
        data=_build_section(DataConfig, raw, "data"),
        model=_build_section(ModelConfig, raw, "model"),
        training=_build_section(TrainingConfig, raw, "training"),
        evaluation=_build_section(EvaluationConfig, raw, "evaluation"),
        paths=_build_section(PathsConfig, raw, "paths"),
        config_path=resolved.resolve(),
    )
    cfg.validate()
    return cfg


__all__ = [
    "DEFAULT_CONFIG_REL_PATH",
    "FALLBACK_TOML_REL_PATH",
    "DataConfig",
    "EvaluationConfig",
    "ExperimentConfig",
    "LSTMConfig",
    "ModelConfig",
    "PathsConfig",
    "TrainingConfig",
    "find_project_root",
    "load_lstm_config",
    "resolve_project_path",
]

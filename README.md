# Football Match Analytics

End-to-end pipeline for scraping WhoScored `matchCentreData` JSON payloads, parsing them into 10 structured CSV tables (per-match and combined), enriching matches with leak-free pre-match ClubElo ratings, building pass-network graph datasets and 26-feature causal LSTM sequence datasets, training GAT+GRU and PyTorch LSTM goal-prediction models in Jupyter notebooks, and running live or offline goal-probability inference.

---

## Project Structure

```text
football-match-analytics/
├── .github/
│   └── workflows/
│       └── ruff.yml              # GitHub Actions CI running Ruff linter (0.17.8)
├── config/
│   ├── match_ids.json            # Catalogue of 24,685 WhoScored match IDs across 22 leagues
│   └── lstm_config.yaml          # Central config for LSTM data, model, training, eval, and paths
├── data/
│   └── raw/                      # Raw WhoScored JSON backups (match_<id>_..._raw.json, gitignored)
├── output/                       # Per-match CSVs, match_elo.csv, elo_cache/, figures/, graph .npz (gitignored)
│   └── combined/                 # Joined multi-match CSVs (combined_*.csv)
├── models/
│   └── LSTM/
│       ├── lstm_goal_predictor.pt       # Trained PyTorch LSTM checkpoint
│       ├── datasets/
│       │   └── lstm_dataset.npz         # Cached compressed LSTM sequence bundle (not tracked in git)
│       └── metrics/                     # Training histories, replay backtests, and summaries (not tracked in git)
├── notebooks/
│   ├── 01_eda_events.ipynb       # Initial single-match exploration using src.parser
│   ├── 02_eda.ipynb              # Multi-match EDA and data quality checks (duckdb, pandas, seaborn)
│   ├── 03_hypothesis.ipynb       # Hypothesis testing on pass length/count vs. goals
│   ├── 04_graphs.ipynb           # Building 23-node pass-network graphs from events (src.graphs)
│   ├── 05_gat.ipynb              # Graph Attention Network + GRU (GAT+GRU) goal prediction
│   ├── 06_lstm.ipynb             # Local PyTorch LSTM training, Platt calibration, and replay eval
│   └── 07_lstm_colab.ipynb       # Google Colab workflow for LSTM training and evaluation
├── src/
│   ├── __init__.py               # Top-level exports (parse_match, exporter, scraper, logging)
│   ├── main.py                   # Main scraping, parsing, and CSV export CLI (python -m src.main)
│   ├── match_ids.py              # Match ID catalogue loader, selector, and CDP scraper CLI
│   ├── scraper.py                # WhoScored scraper (Selenium Chrome or Playwright CDP)
│   ├── parser.py                 # parse_match() orchestrator returning ParsedMatchDataset
│   ├── parsers/                  # Domain-specific sub-parsers
│   │   ├── __init__.py
│   │   ├── events.py             # Match events, incidents, and inferred pass receivers
│   │   ├── qualifiers.py         # Event qualifier mappings and flattened columns
│   │   ├── lineups.py            # Player lineups (players) and tactical formations (formations)
│   │   ├── metadata.py           # Match metadata, minute mapping, lookups, and commonEvents
│   │   ├── stats.py              # Per-minute player stats, team stats, and shot zones
│   │   └── helpers.py            # Shared type coercion, player lookups, and sorting helpers
│   ├── models.py                 # ParsedMatchDataset and ExportedFiles dataclasses
│   ├── exporter.py               # Raw JSON cache/backup and per-match/combined CSV writer
│   ├── elo_fetcher.py            # Leak-free pre-match ClubElo scraper & matcher CLI
│   ├── graphs.py                 # 23-node minute/event pass-network graph & dataset builder
│   ├── lstm_config.py            # Typed YAML/TOML LSTM configuration loader & validator
│   ├── lstm_data.py              # DuckDB 26-feature causal panel builder & .npz export CLI
│   ├── predict_live.py           # Live and offline LSTM goal-probability inference CLI
│   └── logging_utils.py          # Unified Rich logging and progress bars (-v/--verbose, -q/--quiet)
├── tests/
│   ├── conftest.py
│   ├── test_elo_fetcher.py
│   ├── test_logging_utils.py
│   ├── test_lstm_config.py
│   ├── test_lstm_data.py
│   ├── test_match_ids.py
│   ├── test_parser_coverage.py
│   ├── test_parsers.py
│   ├── test_predict_live.py
│   └── test_scraper_exporter.py
├── pyproject.toml                # Pytest, Pyright, and Ruff configuration
└── requirements.txt              # Python dependencies
```

---

## Setup & Installation

### Prerequisites

- **Python 3.13+** (required because `src/match_ids.py` uses `typing.TypeIs`, introduced in Python 3.13).
- **Google Chrome** for default Selenium scraping, or any Chromium-based browser (**Brave**, **Chrome**, or **Edge**) when attaching over Chrome DevTools Protocol (CDP). CDP mode is recommended to minimize Cloudflare challenges.

### Virtual Environment & Dependencies

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Optional GPU (CUDA) PyTorch:**

If you have a CUDA-capable GPU and want GPU acceleration for notebook training:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

Notes:
- `playwright` connects over CDP to your existing Chromium browser, so downloading Playwright's bundled browsers (`playwright install`) is not required for CDP mode.
- `ipykernel` is included in `requirements.txt` for running all Jupyter notebooks with the `.venv` kernel.

### Optional: Start a Chromium Browser for CDP Mode

Both `python -m src.match_ids` and `python -m src.main --cdp-url` can attach to an already-running browser with remote debugging enabled.

**Windows (PowerShell) — Chrome:**

```powershell
& "C:\Program Files\Google\Chrome\Application\chrome.exe" --remote-debugging-port=9222 --user-data-dir="$env:TEMP\chrome-debug"
```

**Windows (PowerShell) — Brave:**

```powershell
& "C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe" --remote-debugging-port=9222 --user-data-dir="$env:TEMP\brave-debug"
```

**macOS / Linux — Chrome:**

```bash
google-chrome --remote-debugging-port=9222 --user-data-dir=/tmp/chrome-debug
# macOS:
# "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --remote-debugging-port=9222 --user-data-dir=/tmp/chrome-debug
```

Once the browser opens, navigate to `https://www.whoscored.com/` and wait until the page loads past any Cloudflare check before running CDP commands.

---

## How to Run Everything

All CLI modules share `-v` / `--verbose` (debug logging) and `-q` / `--quiet` (warnings/errors only, disables progress bars).

### 1. Update or Check the Match ID Catalogue (`src.match_ids`)

Requires an open Chromium browser running with `--remote-debugging-port=9222` and an open `whoscored.com` tab.

```bash
# Compare local config/match_ids.json against WhoScored without saving
python -m src.match_ids --check

# Preview newly discovered finished matches without modifying the file
python -m src.match_ids --dry-run

# Scrape and merge finished matches for all default leagues and seasons
python -m src.match_ids

# Scrape specific stage ID(s) and month range
python -m src.match_ids --stage "Premier League (England):2025/26:24533" --months 202508..202605
```

Key flags:
- `--stage LEAGUE:SEASON:ID[,ID2,...]` — Target specific stage(s) (repeatable).
- `--months YYYYMM [YYYYMM..YYYYMM ...]` — Override automatic season month expansion.
- `--cdp-url URL` — Chromium CDP endpoint (default: `http://127.0.0.1:9222`).
- `--output PATH` — Target JSON path (default: `config/match_ids.json`).
- `--include-upcoming` — Include scheduled, postponed, and live matches (default: finished only).
- `--month-delay SEC` (default: `0.6`) and `--league-delay SEC` (default: `1.5`) — Polite request delays.

### 2. Scrape, Parse & Export Match Data (`src.main`)

Parses matches into per-match CSVs under `output/`, raw JSON backups under `data/raw/`, and joined multi-match tables under `output/combined/`. Cached raw JSONs in `data/raw/` are reused automatically unless `--force-scrape` is passed.

```bash
# List available leagues, seasons, and already-scraped counts
python -m src.main --list-leagues

# Scrape specific WhoScored match IDs
python -m src.main --match-id 1821123 1821124

# Scrape by league and/or season, skipping already-exported CSVs with a delay
python -m src.main --league "Premier League" --season 2024/25 --skip-existing --delay 2.0

# Attach to a running debug browser over CDP (recommended for large batches)
python -m src.main --league "Premier League" --season 2025/26 --skip-existing --cdp-url

# Re-parse existing raw JSON backups offline (no browser launched)
python -m src.main --from-json data/raw/match_1821123_Southampton_vs_Aston_Villa_raw.json

# Process all DEFAULT_MATCH_IDS from config/match_ids.json
python -m src.main
```

Key flags:
- `--match-id` / `-m ID [ID ...]` — One or more numeric match IDs (cannot be combined with `--league` or `--season`).
- `--league` / `-l NAME [...]` — Filter `config/match_ids.json` by exact or substring league name.
- `--season` / `-s KEY [...]` — Filter by season key (e.g. `2024/25`).
- `--list-leagues` — Print league/season match counts and scraped progress, then exit.
- `--from-json` / `-j PATH [...]` — Parse local raw JSON files offline without launching a browser.
- `--skip-existing` — Skip match IDs that already have exported `match_<id>_*_metadata.csv` files in `--output-dir`.
- `--force-scrape` — Re-scrape even when a raw JSON backup already exists in `data/raw/`.
- `--delay` / `-d SEC` — Seconds to wait between consecutive scraped matches (default: `0.0`).
- `--cdp-url [URL]` — Attach to an existing Chromium browser over CDP (default: `http://127.0.0.1:9222`).
- `--headless` — Run Selenium Chrome headless (visible mode is recommended to avoid Cloudflare).
- `--output-dir` / `-o DIR` — Output directory for per-match CSVs (default: `output`).
- `--combined-dir` / `-c DIR` — Output directory for combined CSVs (default: `<output-dir>/combined`).
- `--no-combined` — Skip exporting `output/combined/combined_*.csv`.

### 3. Fetch Pre-Match ClubElo Ratings (`src.elo_fetcher`)

Fetches historical ratings from `https://clubelo.com` and writes strictly causal pre-match ratings (`elo_date = start_date - 1 day`) to `output/match_elo.csv`, caching downloaded HTML and club CSVs under `output/elo_cache/`.

```bash
# Default run (uses paths from config/lstm_config.yaml)
python -m src.elo_fetcher

# Rebuild output/match_elo.csv strictly from cached files (no HTTP requests)
python -m src.elo_fetcher --no-network
```

Key flags:
- `--data-dir DIR` — Metadata CSV directory (default: `paths.data_dir` in config).
- `--output PATH` — Destination CSV path (default: `paths.elo_path` in config).
- `--cache-dir DIR` — Cache root for ranking HTML and club CSVs (default: `<data_dir>/elo_cache`).
- `--delay SEC` — Delay between HTTP requests for uncached pages (default: `0.05`).
- `--no-network` — Use locally cached files only.

### 4. Build the LSTM Sequence Dataset (`src.lstm_data`)

Uses DuckDB to construct the 26-feature causal minute panel, splits by match (no leakage across train/val/test), fits z-score scaling on the training split only, computes auxiliary targets, and saves a compressed `.npz` bundle (default: `models/LSTM/datasets/lstm_dataset.npz`).

```bash
# Build using config/lstm_config.yaml defaults
python -m src.lstm_data

# Override window, horizon, splits, or output path
python -m src.lstm_data --sequence-length 5 --horizon 5 --val-ratio 0.10 --test-ratio 0.10 --output models/LSTM/datasets/lstm_dataset.npz
```

Key flags:
- `--config PATH` — Config file path (default: `config/lstm_config.yaml`).
- `--data-dir DIR` — Input directory with `match_*_*.csv` or `combined/`.
- `--output PATH` — Output `.npz` path (defaults to `paths.dataset_path` in config).
- `--sequence-length L` — Lookback window length in minutes.
- `--horizon M` — Future prediction horizon in minutes.
- `--val-ratio R` / `--test-ratio R` — Match-level validation/test split fractions.
- `--combined-only` — Read `combined/combined_*.csv` only instead of all per-match CSVs.
- `--seed N` — Random seed for match-level splitting.

### 5. Build Pass-Network Graph Datasets (`src.graphs`) & Run Notebooks

`src/graphs.py` is a library module (no CLI) that transforms exported CSVs into 23-node pass-network graphs (`11 home slots`, `11 away slots`, `ball`) with 11 node features and 2 edge channels (`completed passes`, `lost passes`):

```python
from src.graphs import build_event_dataset, build_event_graphs, build_minute_graphs

build_minute_graphs("output")   # -> output/graphs.npz
build_event_graphs("output")    # -> output/graphs_events.npz
build_event_dataset("output")   # -> output/dataset_events.npz
```

To run the notebooks, open them in VS Code with the `.venv` Python kernel or start Jupyter:

```bash
jupyter lab
# or: jupyter notebook
```

Recommended workflow order:
1. `notebooks/01_eda_events.ipynb` — Single-match exploration via `src.parser`.
2. `notebooks/02_eda.ipynb` — Multi-match EDA and quality checks.
3. `notebooks/03_hypothesis.ipynb` — Hypothesis testing on pass sequences vs. goals.
4. `notebooks/04_graphs.ipynb` — Building and visualizing 23-node pass-network graphs.
5. `notebooks/05_gat.ipynb` — GAT+GRU goal-prediction training and evaluation.
6. `notebooks/06_lstm.ipynb` — Local PyTorch LSTM training, Platt calibration, and replay evaluation (reads `config/lstm_config.yaml` and saves checkpoints to `models/LSTM/`).
7. `notebooks/07_lstm_colab.ipynb` — Google Colab version of the LSTM training notebook.

### 6. Run Live or Offline Goal Predictions (`src.predict_live`)

Loads a trained `.pt` checkpoint (default: `models/LSTM/lstm_goal_predictor.pt`, also checking `models/lstm/lstm_goal_predictor.pt`) and outputs Platt-calibrated next-`M`-minute goal probabilities for Home, Away, and Either Team. Live scraping uses Selenium Chrome (note: `--cdp-url` is not supported on `predict_live`).

```bash
# Single live prediction from a WhoScored Match Centre URL or numeric match ID
python -m src.predict_live --url "https://www.whoscored.com/matches/1821123/live"

# Live watch mode (keeps Chrome open and polls every 60 seconds)
python -m src.predict_live --url "https://www.whoscored.com/matches/1821123/live" --watch --interval 60

# Print the minute-by-minute probability timeline accumulated so far
python -m src.predict_live --url "https://www.whoscored.com/matches/1821123/live" --history

# Offline prediction on a saved raw JSON backup (no browser launched)
python -m src.predict_live --from-json "data/raw/match_1821123_Southampton_vs_Aston_Villa_raw.json"
```

Key flags:
- `--url` / `-u URL_OR_ID` — Live WhoScored Match Centre URL or numeric match ID (mutually exclusive with `--from-json`).
- `--from-json` / `-j PATH` — Offline raw match JSON file (skips browser launch).
- `--model` / `-m PATH` — Custom `.pt` checkpoint path.
- `--watch` / `-w` — Continuously poll the live match.
- `--interval SEC` — Polling interval for `--watch` (default: `60`, minimum effective wait: `10`).
- `--history` — Print probabilities for every valid rolling window accumulated so far.
- `--include-current-minute` — Include the latest (potentially incomplete) minute in live snapshots.
- `--headless` — Run Chrome in headless mode (visible mode recommended to avoid Cloudflare).

### 7. Run Tests & Linting

```bash
# Run the full pytest suite
pytest
# (or: python -m pytest -q)

# Check linting and formatting (mirrors .github/workflows/ruff.yml)
ruff check
ruff format --check
```

---

## Data Architecture (10 Parsed CSV Tables)

`parse_match()` returns a `ParsedMatchDataset` containing 10 Pandas DataFrames exported as CSV files (non-empty tables only):

| Table (`DataFrame`) | JSON Source | Key Contents |
| --- | --- | --- |
| **`metadata_df`** | Root keys, `home`, `away`, `referee` | Scores (`score`, `ht_score`, `ft_score`), attendance, venue, referee, managers, starting formations, average ages, team ratings, and half boundaries (`period_N_minute_limit`, `period_N_end_minute`). |
| **`players_df`** | `home.players` / `away.players` | Lineups (`is_first_eleven`), positions, shirt numbers, age/height/weight, substitution minutes/periods (`subbed_in_period`, `subbed_out_period`), and final ratings. |
| **`events_df`** | `events` + player lookup | Timeline (`minute`, `second`, `expanded_minute`), coordinates (`x`, `y`, `end_x`, `end_y`), event/outcome types, flattened qualifiers (`is_key_pass`, `is_big_chance`, `pass_length`, `pass_angle`), related event/player IDs, merged incident descriptions (`event_text`, `satisfiers`, `satisfied_event_type_names`), and inferred pass receiver (`receiver_id`, `receiver_name`). |
| **`formations_df`** | `home.formations` / `away.formations` | Tactical formation intervals (`formation_name`, `start_minute_expanded`, `end_minute_expanded`) with assigned players and slot coordinates (`horizontal`, `vertical`). |
| **`player_stats_df`** | `home/away.players[].stats` | Long-format per-minute player stats (`stat_name`, `minute`, `value`), including `ratings`, `passesTotal`, `touches`, `totalSaves`. |
| **`team_stats_df`** | `home.stats` / `away.stats` | Long-format per-minute team stats (possession, shots, tackles, aerials, clearances, ratings, etc.). |
| **`shot_zones_df`** | `home/away.shotZones` | Per-minute shot and goal counts (`count`, `goal_count`) by goal zone. |
| **`minute_mapping_df`** | `expandedMinutes` | Mapping from (`period_value`, `minute`) to `expanded_minute`. |
| **`lookups_df`** | `_matchCentreEventTypeJson`, `_formationIdNameMappings` | ID-to-name lookup dictionaries (`lookup_type`: `event_type` / `formation`). |
| **`common_events_df`** | `commonEvents` | Flattened entries (`pd.json_normalize`) plus `raw_json`; written only when non-empty. |

> Intentionally omitted: `incidentEvents` (merged by `id` into `events_df`), `stats.minutesWithStats` (redundant minute index), and internal `$idx` / `$len` fields.

---

## LSTM Configuration & Features

All LSTM scripts and notebooks read defaults from [`config/lstm_config.yaml`](config/lstm_config.yaml):

| Section | Key Defaults |
| --- | --- |
| **`experiment`** | `name: multitask_res_lstm`, `use_multitask: true`, `aux_loss_weight: 0.3` |
| **`data`** | `val_ratio: 0.10`, `test_ratio: 0.10`, `sequence_length: 5`, `horizon_minutes: 5`, `use_all_matches: true`, `use_npz_cache: true`, `seed: 42`, `high_xg_threshold: 0.15`, `train_stride: 2` |
| **`model`** | `hidden_size: 16`, `num_layers: 1`, `dropout: 0.5`, `use_residual_skip: true`, `mlp_hidden_size: 0` |
| **`training`** | `batch_size: 128`, `epochs: 30`, `learning_rate: 0.0002`, `weight_decay: 0.05`, `early_stopping_patience: 7`, `pos_weight_scale: 1.0`, `grad_clip: 1.0`, `num_workers: 0` |
| **`evaluation`** | `n_replay_matches: 5`, `alert_top_percent: 20` |
| **`paths`** | `data_dir: output`, `dataset_path: models/LSTM/datasets/lstm_dataset.npz`, `model_path: models/LSTM/lstm_goal_predictor.pt`, `metrics_dir: models/LSTM/metrics`, `elo_path: output/match_elo.csv` |

### Feature Groups (26 Causal Features)

Built strictly from data available up to minute `t` (never leaking future minutes or crossing halftime):

1. **Minute-`t` dynamic activity (10):** `box_touches`, `opp_box_touches`, `box_entries`, `final_third_touches`, `passes_final_third_acc`, `shots_in_box`, `xg_proxy`, `key_passes`, `high_recoveries`, `opp_own_third_turnovers`.
2. **Short-term 5-minute rolling momentum (2):** `box_touches_5m`, `shots_in_box_5m`.
3. **Match-to-date running dominance (6):** `box_touches_rate`, `box_entries_diff_rate`, `poss_share_cum`, `field_tilt_cum`, `avg_x_diff_cum`, `clearances_diff_rate`.
4. **Live game state & clock (4):** `score_diff`, `man_advantage`, `minute_norm`, `is_home`.
5. **Pre-match ClubElo context (4):** `elo_diff`, `team_elo_norm`, `golo_diff`, `has_elo`.

### Multi-Task Auxiliary Targets (2)

Alongside the primary target (goal scored within the next `M` minutes), `src/lstm_data.py` produces:
- `shot_in_box_next_m`
- `high_xg_next_m` (shots exceeding `data.high_xg_threshold`, default `0.15`)

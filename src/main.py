"""CLI and pipeline orchestrator for scraping WhoScored data to CSV.

Exports structured datasets (`events`, `players`, `formations`, `metadata`,
`player_stats`, `team_stats`, `shot_zones`, `minute_mapping`, `lookups`, `common_events`)
as CSV files (`output/`) alongside raw JSON backups (`data/raw/`),
plus combined multi-match datasets in `output/combined/`.

Usage examples:
    1. Scrape (or load from local cache) the configured array of match IDs (`DEFAULT_MATCH_IDS`):
       python -m src.main

    2. Scrape one or more custom WhoScored match IDs:
       python -m src.main --match-id 1729376 1729390

    3. Re-generate per-match and combined CSV files offline from saved raw JSONs:
       python -m src.main --from-json data/raw/*_raw.json
"""

from __future__ import annotations

import argparse
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from time import sleep
from typing import Any

from src.exporter import ExportedFiles, MatchDataExporter
from src.logging_utils import (
    add_logging_args,
    create_progress,
    ensure_logging,
    progress_task,
    setup_logging,
)
from src.match_ids import DEFAULT_MATCH_IDS, MATCH_IDS_BY_SEASON, select_match_ids
from src.models import ParsedMatchDataset
from src.parser import parse_match
from src.scraper import WhoScoredScraper, WhoScoredScraperError

logger = logging.getLogger(__name__)
_METADATA_CSV_ID_RE = re.compile(r"^match_(\d+)(?:_.*)?_metadata\.csv$")


def _find_exported_match_ids(output_dir: str | Path) -> set[int]:
    """Collect integer match IDs that already have exported metadata CSVs in ``output_dir``."""
    root = Path(output_dir)
    if not root.exists():
        return set()
    ids: set[int] = set()
    for csv_path in root.glob("match_*_metadata.csv"):
        if match := _METADATA_CSV_ID_RE.match(csv_path.name):
            ids.add(int(match.group(1)))
    return ids


def format_leagues_table(
    data: Mapping[str, Mapping[str, Sequence[int]]],
    scraped_ids: set[int] | None = None,
) -> str:
    """Format available leagues, scraped/total counts, and per-season counts as an aligned table."""
    if not data:
        return "No leagues configured in match_ids.json."

    rows: list[tuple[str, int, int, str]] = []
    for league_name, season_map in data.items():
        league_ids = [mid for ids in season_map.values() for mid in ids]
        scraped_count = (
            sum(1 for mid in league_ids if mid in scraped_ids) if scraped_ids is not None else 0
        )
        season_str = ", ".join(f"{s}: {len(ids)}" for s, ids in season_map.items())
        rows.append((league_name, scraped_count, len(league_ids), season_str))

    league_w = max(len("League"), len(f"TOTAL ({len(rows)} leagues)"), max(len(r[0]) for r in rows))
    total_all = sum(r[2] for r in rows)
    total_w = max(len("Total"), len(f"{total_all:,}"))

    if scraped_ids is not None:
        total_scraped = sum(r[1] for r in rows)
        scraped_w = max(len("Scraped"), len(f"{total_scraped:,}"))
        header = (
            f"{'League':<{league_w}} | {'Scraped':>{scraped_w}} | {'Total':>{total_w}} | Seasons"
        )
        sep = "-" * max(len(header), league_w + scraped_w + total_w + 48)
        lines = [header, sep]
        lines.extend(
            f"{name:<{league_w}} | {scr:>{scraped_w},} | {tot:>{total_w},} | {seasons}"
            for name, scr, tot, seasons in rows
        )
        lines.append(sep)
        footer = (
            f"{f'TOTAL ({len(rows)} leagues)':<{league_w}} | "
            f"{total_scraped:>{scraped_w},} | {total_all:>{total_w},} |"
        )
        lines.append(footer)
    else:
        header = f"{'League':<{league_w}} | {'Total':>{total_w}} | Seasons"
        sep = "-" * max(len(header), league_w + total_w + 45)
        lines = [header, sep]
        lines.extend(
            f"{name:<{league_w}} | {tot:>{total_w},} | {seasons}" for name, _, tot, seasons in rows
        )
        lines.append(sep)
        lines.append(f"{f'TOTAL ({len(rows)} leagues)':<{league_w}} | {total_all:>{total_w},} |")

    return "\n".join(lines)


def print_summary(
    dataset: ParsedMatchDataset,
    exported: ExportedFiles,
    title: str | None = None,
) -> None:
    """Logs a human-readable overview of a parsed dataset and its exported files."""
    if title is None:
        meta: dict[Any, Any] = (
            dataset.metadata_df.iloc[0].to_dict() if not dataset.metadata_df.empty else {}
        )
        home = meta.get("home_team_name", "Home")
        away = meta.get("away_team_name", "Away")
        title = f"Match Summary: {home} vs {away} (Score: {meta.get('score', 'N/A')})"

    lines = ["=" * 72, title, "=" * 72]
    if exported.raw_json_path is not None:
        lines.append(f"  Match ID         : {dataset.match_id}")
    for table_name, df in dataset.tables().items():
        if not df.empty:
            lines.append(f"  {table_name:<16} : {len(df):,} rows ({len(df.columns)} cols)")

    if (
        exported.raw_json_path is not None
        and not dataset.events_df.empty
        and "event_type" in dataset.events_df.columns
    ):
        lines.append("Top 10 Event Types Captured:")
        counts = dataset.events_df["event_type"].value_counts(dropna=False).head(10)
        for ev_type, count in counts.items():
            lines.append(f"  - {ev_type!s:<22}: {count:>5}")

    lines.append("Exported Files:")
    if exported.raw_json_path is not None:
        lines.append(f"  [Raw JSON]       {exported.raw_json_path.resolve()}")
    for table_name, csv_path in exported.csv_files.items():
        label = f"[{table_name} CSV]"
        lines.append(f"  {label:<16} {csv_path.resolve()}")
    lines.append("=" * 72)
    logger.info("\n%s", "\n".join(lines))


def _partition_match_sources(
    normalized_ids: Sequence[int],
    exporter: MatchDataExporter,
    *,
    force_scrape: bool,
    skip_existing: bool,
) -> tuple[list[Path], list[int], int]:
    """Split match IDs into cached JSON paths, IDs to scrape, and skipped count."""
    cached_paths: list[Path] = []
    ids_to_scrape: list[int] = []
    skipped_existing = 0
    for match_id in normalized_ids:
        if skip_existing and not force_scrape and exporter.has_exported_csv(match_id):
            skipped_existing += 1
            continue
        cached_json = None if force_scrape else exporter.find_cached_raw_json(match_id)
        if cached_json is not None:
            logger.debug("Using cached raw JSON for matchId=%s: %s", match_id, cached_json)
            cached_paths.append(cached_json)
        else:
            ids_to_scrape.append(match_id)
    return cached_paths, ids_to_scrape, skipped_existing


def _log_failed_items(failed_items: Sequence[tuple[str, str]]) -> None:
    """Log a concise summary of skipped matches or JSON files."""
    if not failed_items:
        return
    logger.warning("Skipped %d failed match(es) / file(s):", len(failed_items))
    for source, reason in failed_items:
        logger.warning("  - %s | Reason: %s", source, reason)


def run_pipeline(
    match_ids: int | Sequence[int] | None = None,
    from_json_files: Sequence[str | Path] | None = None,
    output_dir: str | Path = "output",
    raw_dir: str | Path = "data/raw",
    combined_dir: str | Path | None = None,
    export_combined: bool = True,
    headless: bool = False,
    force_scrape: bool = False,
    skip_existing: bool = False,
    delay_seconds: float = 0.0,
    cdp_url: str | None = None,
    *,
    show_progress: bool = True,
) -> list[tuple[ParsedMatchDataset, ExportedFiles]]:
    """Runs the scraping, parsing, and export pipeline for match IDs.

    Reuses cached `data/raw/match_<id>_*.json` files unless `force_scrape=True`,
    skips already-exported CSVs when `skip_existing=True`, waits `delay_seconds` between
    consecutive scraped matches, optionally attaches to a running Chromium browser via
    `cdp_url`, and exports joined multi-match tables to `output/combined/` when
    `export_combined=True`.
    """
    if delay_seconds < 0:
        raise ValueError("delay_seconds must be non-negative.")

    ensure_logging()
    exporter = MatchDataExporter(
        output_dir=output_dir,
        raw_dir=raw_dir,
        combined_dir=combined_dir,
    )
    results: list[tuple[ParsedMatchDataset, ExportedFiles]] = []
    failed_items: list[tuple[str, str]] = []

    json_paths: list[Path] = [Path(p) for p in (from_json_files or [])]
    normalized_ids: list[int] = (
        [match_ids] if isinstance(match_ids, int) else [int(mid) for mid in (match_ids or [])]
    )
    cached_paths, ids_to_scrape, skipped_existing = _partition_match_sources(
        normalized_ids,
        exporter,
        force_scrape=force_scrape,
        skip_existing=skip_existing,
    )
    json_paths.extend(cached_paths)

    if normalized_ids or json_paths:
        logger.info(
            "Pipeline plan: %d cached JSON(s), %d to scrape, %d skipped (output='%s').",
            len(json_paths),
            len(ids_to_scrape),
            skipped_existing,
            output_dir,
        )

    total_work = len(json_paths) + len(ids_to_scrape)
    single_match = total_work == 1

    with create_progress(disable=not show_progress) as progress:
        if json_paths:
            json_task = progress.add_task(
                "Processing cached JSONs",
                total=len(json_paths),
                status="",
            )
            for json_path in json_paths:
                progress.update(json_task, status=json_path.name)
                try:
                    raw_data = exporter.load_raw_json(json_path)
                    dataset = parse_match(raw_data)
                    exported = exporter.export_all(raw_data, dataset, raw_json_path=json_path)
                    if single_match:
                        print_summary(dataset, exported)
                    results.append((dataset, exported))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    logger.error("Skipping JSON file %s due to error: %s", json_path, exc)
                    failed_items.append((str(json_path), str(exc)))
                finally:
                    progress.advance(json_task, 1)
            progress.update(json_task, status="")

        if ids_to_scrape:
            scrape_task = progress.add_task(
                "Scraping WhoScored matches",
                total=len(ids_to_scrape),
                status="",
            )
            with WhoScoredScraper(headless=headless, cdp_url=cdp_url) as scraper:
                for idx, match_id in enumerate(ids_to_scrape, start=1):
                    if idx > 1 and delay_seconds > 0:
                        progress.update(
                            scrape_task,
                            status=f"waiting {delay_seconds:.1f}s -> matchId={match_id}",
                        )
                        logger.debug("Waiting %.1fs before scraping next match...", delay_seconds)
                        sleep(delay_seconds)
                    progress.update(scrape_task, status=f"matchId={match_id}")
                    try:
                        raw_data = scraper.scrape_match(match_id)
                        dataset = parse_match(raw_data)
                        exported = exporter.export_all(
                            raw_data,
                            dataset,
                            overwrite_raw_json=force_scrape,
                        )
                        if single_match:
                            print_summary(dataset, exported)
                        results.append((dataset, exported))
                    except (WhoScoredScraperError, OSError, ValueError, KeyError, TypeError) as exc:
                        logger.error(
                            "[%d/%d] Skipping matchId=%s (failed to scrape/process): %s",
                            idx,
                            len(ids_to_scrape),
                            match_id,
                            exc,
                        )
                        failed_items.append((f"matchId={match_id}", str(exc)))
                    finally:
                        progress.advance(scrape_task, 1)
            progress.update(scrape_task, status="")

        if export_combined and results:
            datasets = [ds for ds, _ in results]
            with progress_task(progress, "Exporting combined CSVs"):
                combined_ds, combined_exported = exporter.export_combined(datasets)
            print_summary(
                combined_ds,
                combined_exported,
                title=f"Combined Dataset Summary ({len(datasets)} matches joined)",
            )

    if not single_match and results:
        logger.info(
            "Processed %d match(es) successfully (%d failed).",
            len(results),
            len(failed_items),
        )
    _log_failed_items(failed_items)
    return results


def parse_cli_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    cli = argparse.ArgumentParser(
        description="Scrape WhoScored match data and export CSV tables for analytics.",
    )
    cli.add_argument(
        "--match-id",
        "-m",
        type=int,
        nargs="+",
        help="One or more WhoScored numeric match IDs (defaults to DEFAULT_MATCH_IDS).",
    )
    cli.add_argument(
        "--league",
        "-l",
        nargs="+",
        help="Filter match_ids.json by one or more league names (exact or substring).",
    )
    cli.add_argument(
        "--season",
        "-s",
        nargs="+",
        help="Filter match_ids.json by one or more season keys (e.g. 2024/25).",
    )
    cli.add_argument(
        "--list-leagues",
        action="store_true",
        help="List available leagues, seasons, and match counts from match_ids.json and exit.",
    )
    cli.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip match IDs that already have exported CSV files in --output-dir.",
    )
    cli.add_argument(
        "--delay",
        "-d",
        type=float,
        default=0.0,
        help="Seconds to wait between consecutive scraped match pages (default: 0.0).",
    )
    cli.add_argument(
        "--from-json",
        "-j",
        nargs="+",
        help="Parse one or more existing raw match JSON files offline instead of launching Chrome.",
    )
    cli.add_argument(
        "--output-dir",
        "-o",
        default="output",
        help="Directory where per-match CSV files will be saved (default: 'output').",
    )
    cli.add_argument(
        "--combined-dir",
        "-c",
        default=None,
        help="Directory where combined CSV files will be saved (default: '<output-dir>/combined').",
    )
    cli.add_argument(
        "--no-combined",
        action="store_true",
        help="Skip generating combined CSV tables across all processed matches.",
    )
    cli.add_argument(
        "--force-scrape",
        action="store_true",
        help="Re-scrape via Selenium even if a raw JSON backup already exists in data/raw/.",
    )
    cli.add_argument(
        "--headless",
        action="store_true",
        help="Run Chrome in headless mode (visible mode is recommended to avoid Cloudflare).",
    )
    cli.add_argument(
        "--cdp-url",
        nargs="?",
        const=WhoScoredScraper.DEFAULT_CDP_URL,
        default=None,
        help=(
            "Attach to a running Chromium browser (Brave, Chrome, Edge, etc.) over CDP "
            f"instead of launching Selenium (default: {WhoScoredScraper.DEFAULT_CDP_URL})."
        ),
    )
    add_logging_args(cli)
    return cli.parse_args(argv)


if __name__ == "__main__":
    cli = parse_cli_args()
    setup_logging(verbose=cli.verbose, quiet=cli.quiet)

    if cli.list_leagues:
        exported_ids = _find_exported_match_ids(cli.output_dir)
        print(format_leagues_table(MATCH_IDS_BY_SEASON, scraped_ids=exported_ids))
        raise SystemExit(0)

    if cli.delay < 0:
        raise SystemExit("Error: --delay must be non-negative.")

    if cli.match_id and (cli.league or cli.season):
        raise SystemExit("Error: --match-id cannot be combined with --league or --season.")

    target_match_ids = cli.match_id
    if not target_match_ids and not cli.from_json:
        if cli.league or cli.season:
            try:
                target_match_ids = select_match_ids(leagues=cli.league, seasons=cli.season)
            except ValueError as exc:
                raise SystemExit(f"Error: {exc}") from exc
            logger.info("Selected %d match ID(s) from match_ids.json.", len(target_match_ids))
        else:
            target_match_ids = DEFAULT_MATCH_IDS

    run_pipeline(
        match_ids=target_match_ids,
        from_json_files=cli.from_json,
        output_dir=cli.output_dir,
        combined_dir=cli.combined_dir,
        export_combined=not cli.no_combined,
        headless=cli.headless,
        force_scrape=cli.force_scrape,
        skip_existing=cli.skip_existing,
        delay_seconds=cli.delay,
        cdp_url=cli.cdp_url,
        show_progress=not cli.quiet,
    )

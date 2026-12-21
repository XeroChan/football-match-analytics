"""Unified Rich-backed logging and progress bar helpers for the codebase.

All logs and progress bars share a single ``Console(stderr=True)`` so they
coordinate cleanly in terminals and notebooks without corrupting tabular CLI
output written to ``stdout``.
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Generator, Iterable, Iterator, Sized
from contextlib import contextmanager
from typing import TypeVar

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.text import Text

__all__ = [
    "add_logging_args",
    "create_progress",
    "ensure_logging",
    "get_console",
    "get_logger",
    "is_progress_enabled",
    "progress_task",
    "setup_logging",
    "track_progress",
]

_T = TypeVar("_T")

_CONSOLE: Console | None = None
_QUIET_MODE: bool = False
_MANAGED_HANDLER_ATTR = "_fma_logging_handler"
_NOISY_LOGGERS: tuple[str, ...] = (
    "urllib3",
    "selenium.webdriver.remote.remote_connection",
    "matplotlib",
    "PIL",
)


def get_console() -> Console:
    """Return the shared ``stderr`` Rich console used by logs and progress bars."""
    global _CONSOLE
    if _CONSOLE is None:
        _CONSOLE = Console(stderr=True)
    return _CONSOLE


def get_logger(name: str) -> logging.Logger:
    """Return a module logger obtained from ``logging.getLogger(name)``."""
    return logging.getLogger(name)


def _resolve_level(level: int | str, *, verbose: bool, quiet: bool) -> int:
    """Resolve effective logging level from explicit flags and level argument."""
    if verbose:
        return logging.DEBUG
    if quiet:
        return logging.WARNING
    if isinstance(level, str):
        resolved = logging.getLevelNamesMapping().get(level.upper())
        if resolved is None:
            raise ValueError(f"Unknown logging level: {level!r}")
        return resolved
    return int(level)


def setup_logging(
    level: int | str = logging.INFO,
    *,
    verbose: bool = False,
    quiet: bool = False,
    show_path: bool = False,
) -> logging.Logger:
    """Configure unified Rich logging on the root logger.

    Removes only previously attached managed handlers and plain
    ``logging.StreamHandler`` instances so pytest's ``caplog`` handler stays intact.

    Args:
        level: Default logging level (int or level name such as ``"INFO"``).
        verbose: When ``True``, forces ``DEBUG`` level and verbose dependency logs.
        quiet: When ``True``, forces ``WARNING`` level and disables progress bars.
        show_path: Whether to display source file paths in log lines.

    Returns:
        The configured root logger.
    """
    global _QUIET_MODE
    resolved_level = _resolve_level(level, verbose=verbose, quiet=quiet)
    _QUIET_MODE = quiet

    root = logging.getLogger()
    for existing in list(root.handlers):
        if getattr(existing, _MANAGED_HANDLER_ATTR, False) or (
            type(existing) is logging.StreamHandler
        ):
            root.removeHandler(existing)

    handler = RichHandler(
        console=get_console(),
        show_time=True,
        show_level=True,
        show_path=show_path,
        rich_tracebacks=True,
        markup=False,
        log_time_format="[%H:%M:%S]",
    )
    handler.setFormatter(logging.Formatter("%(name)s | %(message)s"))
    setattr(handler, _MANAGED_HANDLER_ATTR, True)

    root.addHandler(handler)
    root.setLevel(resolved_level)

    noisy_level = logging.DEBUG if resolved_level <= logging.DEBUG else logging.WARNING
    for noisy_name in _NOISY_LOGGERS:
        logging.getLogger(noisy_name).setLevel(noisy_level)

    return root


def ensure_logging(level: int | str = logging.INFO) -> None:
    """Configure default Rich logging if the root logger has no handlers yet."""
    if not logging.getLogger().handlers:
        setup_logging(level=level)


def add_logging_args(parser: argparse.ArgumentParser) -> None:
    """Add mutually exclusive ``-v/--verbose`` and ``-q/--quiet`` flags to a CLI parser."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable debug logging.",
    )
    group.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        help="Only show warnings and errors and disable progress bars.",
    )


def is_progress_enabled(show_progress: bool = True) -> bool:
    """Return whether progress bars should be rendered right now."""
    return bool(show_progress and not _QUIET_MODE)


class _StatusColumn(ProgressColumn):
    """Render an optional dim ASCII status suffix attached to a progress task."""

    def render(self, task: Task) -> Text:
        status = str(task.fields.get("status", "")).strip()
        if not status:
            return Text("")
        return Text(f"| {status}", style="dim")


def create_progress(*, transient: bool = False, disable: bool = False) -> Progress:
    """Create a Rich ``Progress`` bar sharing the unified logging console."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(bar_width=30),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        _StatusColumn(),
        console=get_console(),
        transient=transient,
        disable=disable or not is_progress_enabled(),
    )


def track_progress(
    iterable: Iterable[_T],
    *,
    description: str,
    total: int | None = None,
    disable: bool = False,
    transient: bool = False,
) -> Iterator[_T]:
    """Iterate over ``iterable`` while rendering a unified Rich progress bar."""
    inferred_total = total
    if inferred_total is None and isinstance(iterable, Sized):
        inferred_total = len(iterable)
    with create_progress(transient=transient, disable=disable) as progress:
        task_id = progress.add_task(description, total=inferred_total, status="")
        for item in iterable:
            yield item
            progress.advance(task_id, 1)


@contextmanager
def progress_task(
    progress: Progress,
    description: str,
    *,
    total: int | None = None,
    status: str = "",
) -> Generator[TaskID]:
    """Context manager that creates a task and marks it complete on clean exit."""
    task_id = progress.add_task(description, total=total, status=status)
    try:
        yield task_id
    except Exception:
        progress.update(task_id, status="failed")
        raise
    if total is None:
        progress.update(task_id, total=1, completed=1, status="")
    else:
        progress.update(task_id, completed=total, status="")

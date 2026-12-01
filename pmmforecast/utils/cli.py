"""Helpers shared by every CLI in :mod:`pmmforecast.run_*`.

Five CLIs (`run_simulator`, `run_filter`, `run_predictor`,
`run_theoretical_error`, `run_grid_analysis`) all need to:

1. Add the `--config` and `--log-file` flags to their argparse parser.
2. Configure the package logger from `--verbose`.
3. Load a TOML session config (or default to `SessionConfig()`).
4. Apply CLI overrides on top of the loaded session.

This module factors that boilerplate into two helpers — one for parser
augmentation, one for the post-parse ``SessionConfig`` build — so
adding a new flag stays in one place.
"""

from __future__ import annotations

import argparse
from typing import Any

from pmmforecast.utils.config import SessionConfig, apply_cli_overrides, load_session
from pmmforecast.utils.log import setup_logging


def add_cli_common_flags(parser: argparse.ArgumentParser) -> None:
    """Attach ``--config`` and ``--log-file`` to ``parser``."""
    parser.add_argument(
        "--config",
        default=None,
        help="path to a TOML session config (overridden by explicit CLI flags)",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="optional log file (DEBUG level, appended to)",
    )


def prepare_session(args: argparse.Namespace, overrides: dict[str, Any]) -> SessionConfig:
    """Materialise the ``SessionConfig`` for a CLI run.

    1. Wires :func:`pmmforecast.utils.log.setup_logging` to ``args.verbose`` and
       ``args.log_file``.
    2. Loads ``args.config`` if given, otherwise creates a default
       :class:`~pmmforecast.utils.config.SessionConfig`.
    3. Applies the ``overrides`` mapping (typically a dict of
       ``"section.key": getattr(args, ...)`` pairs) on top.
    4. Returns the merged session.

    Parameters
    ----------
    args
        The :class:`argparse.Namespace` produced by ``parser.parse_args()``.
        Must carry ``verbose``, ``config`` and ``log_file`` attributes —
        i.e. the parser was set up with
        :func:`pmmforecast.utils.parser.add_args_to_parser` and
        :func:`add_cli_common_flags`.
    overrides
        Dotted-path → value mapping forwarded to
        :func:`pmmforecast.utils.config.merge_cli_overrides`. Values of ``None``
        are skipped (so the session keeps its defaults).
    """
    setup_logging(args.verbose, log_file=args.log_file)
    session = load_session(args.config) if args.config else SessionConfig()
    apply_cli_overrides(session, **overrides)
    return session

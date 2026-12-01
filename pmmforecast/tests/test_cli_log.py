"""Coverage tests for ``pmmforecast.utils.cli`` and ``pmmforecast.utils.log``.

The ``cli.py`` helpers are exercised end-to-end by ``test_run_helpers.py``
through ``main()`` paths, but a few branches (unknown override paths,
``--config`` loading, ``log_file`` plumbing) are easier to drive directly.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pytest

from pmmforecast.utils.cli import add_cli_common_flags, prepare_session
from pmmforecast.utils.config import SessionConfig, save_session
from pmmforecast.utils.exceptions import ConfigError
from pmmforecast.utils.log import get_logger, setup_logging

# ---------------------------------------------------------------------------
# pmmforecast.utils.cli
# ---------------------------------------------------------------------------


def _parser_with_common_flags() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verbose", type=int, default=1)
    add_cli_common_flags(parser)
    return parser


class TestAddCliCommonFlags:
    def test_adds_config_and_log_file(self) -> None:
        parser = _parser_with_common_flags()
        args = parser.parse_args([])
        assert args.config is None
        assert args.log_file is None

    def test_parses_config_and_log_file(self) -> None:
        parser = _parser_with_common_flags()
        args = parser.parse_args(["--config", "/tmp/x.toml", "--log-file", "/tmp/y.log"])
        assert args.config == "/tmp/x.toml"
        assert args.log_file == "/tmp/y.log"


class TestPrepareSession:
    def test_default_session_no_config(self) -> None:
        parser = _parser_with_common_flags()
        args = parser.parse_args([])
        session = prepare_session(args, {"simulation.n_samples": 42})
        assert isinstance(session, SessionConfig)
        assert session.simulation.n_samples == 42

    def test_loads_config_and_applies_overrides(self, tmp_path: Path) -> None:
        # Save a session with non-default n_samples, then load + override n_exp.
        original = SessionConfig()
        original.simulation.n_samples = 99
        original.simulation.n_exp = 7
        config_path = save_session(original, tmp_path / "session.toml")

        parser = _parser_with_common_flags()
        args = parser.parse_args(["--config", str(config_path)])
        session = prepare_session(args, {"simulation.n_exp": 13})
        # n_samples kept from the file; n_exp overridden by the CLI.
        assert session.simulation.n_samples == 99
        assert session.simulation.n_exp == 13

    def test_unknown_override_raises(self) -> None:
        parser = _parser_with_common_flags()
        args = parser.parse_args([])
        with pytest.raises(ConfigError):
            prepare_session(args, {"nonexistent.key": 1})


# ---------------------------------------------------------------------------
# pmmforecast.utils.log
# ---------------------------------------------------------------------------


class TestSetupLogging:
    def test_default_attaches_console_handler(self) -> None:
        setup_logging(verbose=1)
        logger = logging.getLogger("pmmforecast")
        # At least one non-NullHandler should be present.
        non_null = [h for h in logger.handlers if not isinstance(h, logging.NullHandler)]
        assert len(non_null) >= 1

    def test_log_file_handler_writes_to_path(self, tmp_path: Path) -> None:
        log_path = tmp_path / "logs" / "run.log"
        setup_logging(verbose=2, log_file=log_path)
        get_logger("pmmforecast.tests").info("ping")
        # FileHandler buffers may not flush immediately — close & flush.
        for h in logging.getLogger("pmmforecast").handlers:
            h.flush()
        assert log_path.is_file()
        assert "ping" in log_path.read_text()

    def test_verbose_clamping(self) -> None:
        # Out-of-range verbose values are clamped to [0, 2].
        setup_logging(verbose=99)
        # No assertion — just that it doesn't raise.
        setup_logging(verbose=-1)

    def test_idempotent(self) -> None:
        # Calling setup_logging twice replaces handlers, doesn't accumulate.
        setup_logging(verbose=1)
        n1 = len(logging.getLogger("pmmforecast").handlers)
        setup_logging(verbose=2)
        n2 = len(logging.getLogger("pmmforecast").handlers)
        assert n2 == n1


class TestGetLogger:
    def test_root_when_no_name(self) -> None:
        log = get_logger()
        assert log.name == "pmmforecast"

    def test_prg_namespace_remapped(self) -> None:
        # The remapping replaces only the leading ``pmmforecast`` prefix; the
        # subpackage (``inference``, ``models``, ``analysis`` since v0.18.0,
        # or ``classes`` for legacy paths) is preserved.
        log = get_logger("pmmforecast.inference.pmm_filter")
        assert log.name == "pmmforecast.inference.pmm_filter"

    def test_arbitrary_name_attached_to_package_logger(self) -> None:
        log = get_logger("foo.bar.baz")
        assert log.name == "pmmforecast.foo.bar.baz"

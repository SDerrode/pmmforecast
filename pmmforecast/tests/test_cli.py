"""Smoke tests for the CLI entry points (subprocess invocation).

We invoke each entry point through ``python -m pmmforecast.run_*`` rather than the
console-script names (``pmmforecast-*``) so the tests do not depend on the
test runner having the venv ``Scripts`` / ``bin`` directory on ``$PATH``.

The new logging stack (``rich.logging.RichHandler``) writes to ``stderr`` by
default, so the assertions check the union of ``stdout`` and ``stderr``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

MODULES = [
    "pmmforecast.run_simulator",
    "pmmforecast.run_filter",
    "pmmforecast.run_predictor",
    "pmmforecast.run_theoretical_error",
    "pmmforecast.run_grid_analysis",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_help(module: str) -> None:
    """Every CLI module must respond to ``--help`` with exit code 0."""
    proc = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"{module} --help failed:\n{proc.stderr}"
    assert "usage" in proc.stdout.lower()


def test_filter_runs_on_tiny_input(tmp_path) -> None:
    """``pmmforecast.run_filter`` should complete on a tiny config."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pmmforecast.run_filter",
            "--n-samples",
            "5",
            "--n-exp",
            "2",
            "--repobase",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "PMM filter MSE" in combined


def test_simulator_runs_on_tiny_input() -> None:
    """``pmmforecast.run_simulator`` should print empirical means on a tiny config."""
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pmmforecast.run_simulator",
            "--n-samples",
            "100",
            "--n-exp",
            "2",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "mean E[X]" in combined


def test_filter_accepts_config_file(tmp_path) -> None:
    """``pmmforecast.run_filter`` accepts a TOML session config and runs from it."""
    config = tmp_path / "session.toml"
    config.write_text("[simulation]\nn_samples = 5\nn_exp = 2\n[output]\nrepobase = " + repr(str(tmp_path)) + "\n")
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pmmforecast.run_filter",
            "--config",
            str(config),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    combined = proc.stdout + proc.stderr
    assert "PMM filter MSE" in combined

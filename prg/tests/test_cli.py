"""Smoke tests for the CLI entry points (subprocess invocation).

We invoke each entry point through ``python -m prg.run_*`` rather than the
console-script names (``pmmforecast-*``) so the tests do not depend on the
test runner having the venv ``Scripts`` / ``bin`` directory on ``$PATH``.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

MODULES = [
    "prg.run_simulator",
    "prg.run_filter",
    "prg.run_predictor",
    "prg.run_theoretical_error",
    "prg.run_grid_analysis",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_help(module: str) -> None:
    """Every CLI module must respond to ``--help`` with exit code 0."""
    proc = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        capture_output=True, text=True, check=False, timeout=30,
    )
    assert proc.returncode == 0, f"{module} --help failed:\n{proc.stderr}"
    assert "usage" in proc.stdout.lower()


def test_filter_runs_on_tiny_input(tmp_path) -> None:
    """``prg.run_filter`` should complete on a tiny config."""
    proc = subprocess.run(
        [
            sys.executable, "-m", "prg.run_filter",
            "--n-samples", "5", "--n-exp", "2",
            "--repobase", str(tmp_path),
        ],
        capture_output=True, text=True, check=False, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "PMM filter MSE" in proc.stdout


def test_simulator_runs_on_tiny_input() -> None:
    """``prg.run_simulator`` should print empirical means on a tiny config."""
    proc = subprocess.run(
        [
            sys.executable, "-m", "prg.run_simulator",
            "--n-samples", "100", "--n-exp", "2",
        ],
        capture_output=True, text=True, check=False, timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "mean E[X]" in proc.stdout

"""Shared CLI argument parser helpers."""

from __future__ import annotations

import argparse
import os

EPS: float = 1e-15

_OPTION_REGISTRY: dict[str, dict] = {
    "repobase": {
        "flag": "--repobase", "action": "store", "default": "./data", "dest": "repobase",
        "help": "base directory for data read/write (default: ./data)",
    },
    "n_samples": {
        "flag": "--n-samples", "action": "store", "type": int, "default": 100, "dest": "n_samples",
        "help": "number of samples to process (default: 100)",
    },
    "start_predict_index": {
        "flag": "--start-predict-index", "action": "store", "type": int, "default": 10,
        "dest": "start_predict_index",
        "help": "index at which prediction starts (default: 10)",
    },
    "n_exp": {
        "flag": "--n-exp", "action": "store", "type": int, "default": 1, "dest": "n_exp",
        "help": "number of Monte-Carlo experiments (default: 1)",
    },
    "grid_samples": {
        "flag": "--grid-samples", "action": "store", "type": int, "default": 0, "dest": "grid_samples",
        "help": "number of samples per axis for the (a,b,c,d,e) grid scan (0=disabled)",
    },
    "predict_threshold": {
        "flag": "--predict-threshold", "action": "store", "type": float, "default": 0.01,
        "dest": "predict_threshold",
        "help": "threshold below which the prediction MSE is considered converged (default: 0.01)",
    },
    "with_2sigma": {
        "flag": "--with-2sigma", "action": "store_true", "dest": "with_2sigma",
        "help": "overlay 2-sigma confidence intervals on the trajectory plots",
    },
}


def add_args_to_parser(parser: argparse.ArgumentParser, options: list[str]) -> None:
    """Add the requested CLI flags to ``parser``.

    Always adds ``--verbose`` and ``--plot``. The remaining flags are taken
    from ``_OPTION_REGISTRY`` keyed by the names listed in ``options``.
    """
    parser.add_argument(
        "--verbose", action="store", type=int, choices=range(0, 3), default=1,
        dest="verbose", help="verbose level (0–2)",
    )
    parser.add_argument(
        "--plot", action="store_true", dest="plot",
        help="save plots to disk",
    )

    for name in options:
        spec = _OPTION_REGISTRY.get(name)
        if spec is None:
            raise KeyError(f"Unknown CLI option: {name!r}")
        flag = spec["flag"]
        kwargs = {k: v for k, v in spec.items() if k != "flag"}
        parser.add_argument(flag, **kwargs)


def exec_and_check(cmd: str) -> None:
    """Run ``cmd`` via ``os.system`` and ``sys.exit(1)`` on non-zero status."""
    status = os.system("python " + cmd)
    if status != 0:
        print(f"----> Error executing: {cmd}")
        print(f"----> exit status = {status}")
        raise SystemExit(1)

"""Shared CLI argument parser helpers."""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import Any

EPS: float = 1e-15


@dataclass(frozen=True)
class CliOption:
    """One row of the CLI-option registry consumed by :func:`add_args_to_parser`.

    Each instance describes a single ``--flag`` and the ``parser.add_argument``
    keyword arguments to forward. Keeps the registry typed instead of a
    free-form dict-of-dicts.
    """

    flag: str
    dest: str
    help: str
    default: Any = None
    action: str = "store"
    type_: type | None = None
    choices: Any = None

    def add_to(self, parser: argparse.ArgumentParser) -> None:
        kwargs: dict[str, Any] = {"dest": self.dest, "help": self.help, "action": self.action}
        if self.action == "store_true":
            # ``store_true`` is incompatible with default/type/choices.
            parser.add_argument(self.flag, **kwargs)
            return
        kwargs["default"] = self.default
        if self.type_ is not None:
            kwargs["type"] = self.type_
        if self.choices is not None:
            kwargs["choices"] = self.choices
        parser.add_argument(self.flag, **kwargs)


_OPTION_REGISTRY: dict[str, CliOption] = {
    "repobase": CliOption(
        flag="--repobase",
        dest="repobase",
        default="./data",
        help="base directory for data read/write (default: ./data)",
    ),
    "n_samples": CliOption(
        flag="--n-samples",
        dest="n_samples",
        type_=int,
        default=100,
        help="number of samples to process (default: 100)",
    ),
    "start_predict_index": CliOption(
        flag="--start-predict-index",
        dest="start_predict_index",
        type_=int,
        default=10,
        help="index at which prediction starts (default: 10)",
    ),
    "n_exp": CliOption(
        flag="--n-exp",
        dest="n_exp",
        type_=int,
        default=1,
        help="number of Monte-Carlo experiments (default: 1)",
    ),
    "grid_samples": CliOption(
        flag="--grid-samples",
        dest="grid_samples",
        type_=int,
        default=0,
        help="number of samples per axis for the (a,b,c,d,e) grid scan (0=disabled)",
    ),
    "predict_threshold": CliOption(
        flag="--predict-threshold",
        dest="predict_threshold",
        type_=float,
        default=0.01,
        help="threshold below which the prediction MSE is considered converged (default: 0.01)",
    ),
    "with_2sigma": CliOption(
        flag="--with-2sigma",
        dest="with_2sigma",
        action="store_true",
        help="overlay 2-sigma confidence intervals on the trajectory plots",
    ),
}


def add_args_to_parser(parser: argparse.ArgumentParser, options: list[str]) -> None:
    """Add the requested CLI flags to ``parser``.

    Always adds ``--verbose`` and ``--plot``. The remaining flags are taken
    from ``_OPTION_REGISTRY`` keyed by the names listed in ``options``.
    """
    parser.add_argument(
        "--verbose",
        action="store",
        type=int,
        choices=range(0, 3),
        default=1,
        dest="verbose",
        help="verbose level (0–2)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        dest="plot",
        help="save plots to disk",
    )
    for name in options:
        spec = _OPTION_REGISTRY.get(name)
        if spec is None:
            raise KeyError(f"Unknown CLI option: {name!r}")
        spec.add_to(parser)


def exec_and_check(cmd: str) -> None:
    """Run ``cmd`` via ``os.system`` and ``sys.exit(1)`` on non-zero status."""
    status = os.system("python " + cmd)
    if status != 0:
        print(f"----> Error executing: {cmd}")
        print(f"----> exit status = {status}")
        raise SystemExit(1)

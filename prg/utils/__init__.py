"""Utility helpers (CLI parser, plotting, IO, logging, config, exceptions)."""

from prg.utils.cli import add_cli_common_flags, prepare_session
from prg.utils.config import (
    ModelConfig,
    OutputConfig,
    PredictorConfig,
    SessionConfig,
    SimulationConfig,
    TheoreticalConfig,
    apply_cli_overrides,
    load_session,
    merge_cli_overrides,
    save_session,
)
from prg.utils.exceptions import (
    ConfigError,
    ConvergenceError,
    NumericError,
    ParamPMMError,
    PMMError,
)
from prg.utils.io import set_dir
from prg.utils.log import get_logger, setup_logging
from prg.utils.parser import EPS, add_args_to_parser, exec_and_check

__all__ = [
    "EPS",
    "ConfigError",
    "ConvergenceError",
    "ModelConfig",
    "NumericError",
    "OutputConfig",
    "PMMError",
    "ParamPMMError",
    "PredictorConfig",
    "SessionConfig",
    "SimulationConfig",
    "TheoreticalConfig",
    "add_args_to_parser",
    "add_cli_common_flags",
    "apply_cli_overrides",
    "exec_and_check",
    "get_logger",
    "load_session",
    "merge_cli_overrides",
    "prepare_session",
    "save_session",
    "set_dir",
    "setup_logging",
]

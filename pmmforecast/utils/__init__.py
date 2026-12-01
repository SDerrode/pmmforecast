"""Utility helpers (CLI parser, plotting, IO, logging, config, exceptions)."""

from pmmforecast.utils.cli import add_cli_common_flags, prepare_session
from pmmforecast.utils.config import (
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
from pmmforecast.utils.exceptions import (
    ConfigError,
    ConvergenceError,
    NumericError,
    ParamPMMError,
    PMMError,
)
from pmmforecast.utils.io import set_dir
from pmmforecast.utils.log import get_logger, setup_logging
from pmmforecast.utils.parser import EPS, add_args_to_parser, exec_and_check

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

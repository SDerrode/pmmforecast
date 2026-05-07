"""Centralised logging configuration for pmmforecast.

A single :class:`rich.logging.RichHandler` is attached to the root
``pmmforecast`` logger; every module gets its child via :func:`get_logger`.
The CLIs call :func:`setup_logging` once at startup, mapping their
``--verbose`` integer to a log level.

Pure-library use cases (notebooks, third-party scripts) can stay completely
unaware of this module: until ``setup_logging`` is called, the package emits
nothing thanks to the ``NullHandler`` attached at import time.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from rich.logging import RichHandler

_PACKAGE_LOGGER_NAME = "pmmforecast"
_VERBOSE_TO_LEVEL: dict[int, int] = {
    0: logging.WARNING,
    1: logging.INFO,
    2: logging.DEBUG,
}

# Attach a NullHandler at import time so library users see no log output
# unless they explicitly call setup_logging.
logging.getLogger(_PACKAGE_LOGGER_NAME).addHandler(logging.NullHandler())


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger of the package logger.

    Pass the calling module's ``__name__`` to get a hierarchical logger
    (``pmmforecast.classes.pmm_filter`` etc.). Modules outside the
    ``prg.*`` namespace can pass their own name and they will be attached
    to the package logger as a fallback.
    """
    if name is None or not name.startswith(_PACKAGE_LOGGER_NAME):
        # ``prg`` is the import name but the public package label is
        # ``pmmforecast``; map the former onto the latter.
        if name and name.startswith("prg"):
            name = name.replace("prg", _PACKAGE_LOGGER_NAME, 1)
        else:
            name = f"{_PACKAGE_LOGGER_NAME}.{name}" if name else _PACKAGE_LOGGER_NAME
    return logging.getLogger(name)


def setup_logging(
    verbose: int = 1,
    log_file: str | os.PathLike | None = None,
    *,
    rich_tracebacks: bool = True,
) -> logging.Logger:
    """Configure the package logger for CLI use.

    Parameters
    ----------
    verbose
        ``0`` → ``WARNING``, ``1`` → ``INFO``, ``2`` → ``DEBUG``. Anything
        outside of ``[0, 2]`` is clamped.
    log_file
        Optional path; when given, every record is also written there at
        ``DEBUG`` level. Useful for archiving long Monte-Carlo runs.
    rich_tracebacks
        Whether to install rich's traceback rendering on the console
        handler. Disable for plain ASCII logs (e.g. CI grep).
    """
    level = _VERBOSE_TO_LEVEL.get(max(0, min(verbose, 2)), logging.INFO)
    logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    logger.setLevel(logging.DEBUG)  # let handlers do the filtering

    # Drop any previously installed handlers (re-running setup_logging
    # in the same process — e.g. notebooks — must not double up).
    for handler in list(logger.handlers):
        if not isinstance(handler, logging.NullHandler):
            logger.removeHandler(handler)

    console = RichHandler(
        level=level,
        rich_tracebacks=rich_tracebacks,
        show_time=True,
        show_path=False,
        markup=False,
    )
    console.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    logger.addHandler(console)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
                datefmt="%Y-%m-%dT%H:%M:%S",
            )
        )
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger

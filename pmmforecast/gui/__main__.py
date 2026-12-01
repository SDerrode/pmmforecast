"""Entry point for ``python -m pmmforecast.gui`` and ``pmmforecast-gui``."""

from __future__ import annotations

import argparse
import sys

from pmmforecast.utils.config import SessionConfig, load_session
from pmmforecast.utils.exceptions import ConfigError
from pmmforecast.utils.log import get_logger, setup_logging

_LOGGER = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="pmmforecast — Qt6 interactive GUI")
    parser.add_argument("--config", default=None, help="optional starting TOML session")
    parser.add_argument(
        "--verbose",
        type=int,
        choices=range(0, 3),
        default=1,
        help="verbose level (0=WARNING, 1=INFO, 2=DEBUG)",
    )
    parser.add_argument("--log-file", default=None)
    args = parser.parse_args()

    setup_logging(args.verbose, log_file=args.log_file)

    # Configure the matplotlib Qt backend before importing the window —
    # this is the cheap, side-effect-free path; the heavy QApplication
    # lives behind the optional [gui] dependency.
    try:
        from pmmforecast.gui.main_window import MainWindow, configure_matplotlib_backend
    except ImportError as exc:  # pragma: no cover — defensive
        _LOGGER.error(
            "Failed to import the GUI; install with `pip install -e .[gui]`: %s",
            exc,
        )
        sys.exit(1)

    configure_matplotlib_backend()

    from PyQt6.QtWidgets import QApplication

    if args.config is not None:
        try:
            session = load_session(args.config)
        except ConfigError as exc:
            _LOGGER.error("invalid TOML config: %s", exc)
            sys.exit(1)
    else:
        session = SessionConfig()

    app = QApplication(sys.argv)
    window = MainWindow(session)
    window.resize(900, 700)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

"""Backward-compat shim: real code lives in :mod:`pmmforecast.analysis.grid_analysis`.

This module is preserved so existing ``from pmmforecast.classes.grid_analysis import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.analysis.grid_analysis` directly.
"""

from pmmforecast.analysis.grid_analysis import *  # noqa: F403

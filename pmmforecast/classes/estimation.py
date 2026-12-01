"""Backward-compat shim: real code lives in :mod:`pmmforecast.inference.estimation`.

This module is preserved so existing ``from pmmforecast.classes.estimation import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.inference.estimation` directly.
"""

from pmmforecast.inference.estimation import *  # noqa: F403

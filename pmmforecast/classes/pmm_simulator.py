"""Backward-compat shim: real code lives in :mod:`pmmforecast.models.pmm_simulator`.

This module is preserved so existing ``from pmmforecast.classes.pmm_simulator import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.models.pmm_simulator` directly.
"""

from pmmforecast.models.pmm_simulator import *  # noqa: F403

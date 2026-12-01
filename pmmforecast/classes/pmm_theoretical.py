"""Backward-compat shim: real code lives in :mod:`pmmforecast.analysis.pmm_theoretical`.

This module is preserved so existing ``from pmmforecast.classes.pmm_theoretical import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.analysis.pmm_theoretical` directly.
"""

from pmmforecast.analysis.pmm_theoretical import *  # noqa: F403

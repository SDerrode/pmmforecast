"""Backward-compat shim: real code lives in :mod:`pmmforecast.models.param_pmm`.

This module is preserved so existing ``from pmmforecast.classes.param_pmm import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.models.param_pmm` directly.
"""

from pmmforecast.models.param_pmm import *  # noqa: F403

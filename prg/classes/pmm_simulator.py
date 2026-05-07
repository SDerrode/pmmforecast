"""Backward-compat shim: real code lives in :mod:`prg.models.pmm_simulator`.

This module is preserved so existing ``from prg.classes.pmm_simulator import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.models.pmm_simulator` directly.
"""

from prg.models.pmm_simulator import *  # noqa: F403

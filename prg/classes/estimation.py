"""Backward-compat shim: real code lives in :mod:`prg.inference.estimation`.

This module is preserved so existing ``from prg.classes.estimation import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.inference.estimation` directly.
"""

from prg.inference.estimation import *  # noqa: F403

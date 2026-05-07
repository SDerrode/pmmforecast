"""Backward-compat shim: real code lives in :mod:`prg.inference.pmm_filter`.

This module is preserved so existing ``from prg.classes.pmm_filter import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.inference.pmm_filter` directly.
"""

from prg.inference.pmm_filter import *  # noqa: F403

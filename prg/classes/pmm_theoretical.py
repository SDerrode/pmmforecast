"""Backward-compat shim: real code lives in :mod:`prg.analysis.pmm_theoretical`.

This module is preserved so existing ``from prg.classes.pmm_theoretical import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.analysis.pmm_theoretical` directly.
"""

from prg.analysis.pmm_theoretical import *  # noqa: F403

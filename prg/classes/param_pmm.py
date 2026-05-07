"""Backward-compat shim: real code lives in :mod:`prg.models.param_pmm`.

This module is preserved so existing ``from prg.classes.param_pmm import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.models.param_pmm` directly.
"""

from prg.models.param_pmm import *  # noqa: F403

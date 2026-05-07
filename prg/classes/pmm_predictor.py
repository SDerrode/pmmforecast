"""Backward-compat shim: real code lives in :mod:`prg.inference.pmm_predictor`.

This module is preserved so existing ``from prg.classes.pmm_predictor import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.inference.pmm_predictor` directly.
"""

from prg.inference.pmm_predictor import *  # noqa: F403

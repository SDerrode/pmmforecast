"""Backward-compat shim: real code lives in :mod:`prg.models.reference_models`.

This module is preserved so existing ``from prg.classes.reference_models import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`prg.models.reference_models` directly.
"""

from prg.models.reference_models import *  # noqa: F403

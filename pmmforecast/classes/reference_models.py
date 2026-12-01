"""Backward-compat shim: real code lives in :mod:`pmmforecast.models.reference_models`.

This module is preserved so existing ``from pmmforecast.classes.reference_models import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.models.reference_models` directly.
"""

from pmmforecast.models.reference_models import *  # noqa: F403

"""Backward-compat shim: real code lives in :mod:`pmmforecast.inference.hypothesis_test`.

This module is preserved so existing ``from pmmforecast.classes.hypothesis_test import X``
imports keep working after the v0.18.0 package split. New code should
import from :mod:`pmmforecast.inference.hypothesis_test` directly.
"""

from pmmforecast.inference.hypothesis_test import *  # noqa: F403

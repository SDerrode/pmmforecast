"""PyQt6 GUI for pmmforecast.

Run with::

    pmmforecast-gui                     # console-script entry point
    python -m pmmforecast.gui                   # equivalent

Requires the optional ``[gui]`` extras::

    pip install -e ".[gui]"

The single-window MVP exposes sliders for the five model parameters
``(a, b, c, d, e)``, lets the user trigger the closed-form theoretical
recursions or a Monte-Carlo experiment, and embeds a matplotlib panel
showing the X trajectory and the per-step MSE.
"""

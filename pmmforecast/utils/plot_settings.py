"""Shared matplotlib defaults for the package."""

import matplotlib.pyplot as plt

DPI: int = 300
FACECOLOR: str = "#AAAAAA"
COLOR_CYCLE: list[str] = plt.rcParams["axes.prop_cycle"].by_key()["color"]

SMALL_SMALL_SIZE: int = 6
SMALL_SIZE: int = 6
MEDIUM_SIZE: int = 8
BIGGER_SIZE: int = 10

plt.rc("font", size=SMALL_SIZE)
plt.rc("axes", titlesize=SMALL_SIZE)
plt.rc("axes", labelsize=MEDIUM_SIZE)
plt.rc("xtick", labelsize=SMALL_SIZE)
plt.rc("ytick", labelsize=SMALL_SIZE)
plt.rc("legend", fontsize=SMALL_SIZE)
plt.rc("figure", titlesize=BIGGER_SIZE)

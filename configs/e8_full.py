"""E8 — the full point-only framework.

E7 + everything: point CE, point-derived prototypes, teacher/student pseudo
labeling with per-pixel gating, prototype regularisation + memory bank,
negative prompt calibration, confidence-aware fusion, structural regulariser.
"""
from dataclasses import replace

from e7_structural import CONFIG as E7

CONFIG = replace(E7, experiment="E8")

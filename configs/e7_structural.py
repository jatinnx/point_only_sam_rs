"""E7 — E6 + structural regulariser.

Image-aware boundary smoothness loss: similar-looking neighbouring pixels
should have similar predictions, while strong image edges suppress smoothing.
This is the dense-structure prior that does NOT require any dense mask.
"""
from dataclasses import replace

from e6_fusion import CONFIG as E6

CONFIG = replace(E6, experiment="E7", use_structural_loss=True)

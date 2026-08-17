"""E2 — E1 + point-derived prototypes.

Prototypes are initialised by aggregating point features across the ENTIRE
training set before epoch 1 (not from the first batch). During training the
model is distilled toward its own prototype-refined predictions on pixels with
strong prototype evidence (top-2 cosine margin), so the prototypes become a
measurable supervision source on top of point CE.
"""
from dataclasses import replace

from e1_point_only import CONFIG as E1

CONFIG = replace(E1, experiment="E2", use_prototypes=True)

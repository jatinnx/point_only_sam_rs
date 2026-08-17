"""E6 — E5 + confidence-aware fusion.

The per-pixel acceptance gate becomes a three-component confidence score:
C(x) = lam_a * point_agreement + lam_b * boundary_score + lam_c * prototype_cosine(x).
All three components are always computed; only the gate behaviour changes.
"""
from dataclasses import replace

from e5_neg_prompts import CONFIG as E5

CONFIG = replace(E5, experiment="E6", use_confidence_fusion=True)

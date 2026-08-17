"""E3 — E2 + teacher/student pseudo-labeling.

EMA teacher produces pseudo labels by fusing semantic + SAM prompt masks +
prototype distributions; a per-pixel confidence gate (max fused prob, ramping
0.70 -> 0.80) decides which pixels the student trains on. l_pseudo warms up
from 0 over pseudo_warmup_epochs. Teacher/student consistency loss added.
"""
from dataclasses import replace

from e2_prototypes import CONFIG as E2

CONFIG = replace(E2, experiment="E3", use_teacher_student=True, use_sam_prompt_masks=True)

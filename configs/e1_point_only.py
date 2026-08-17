"""E1 — SAM + point supervision only.

The dumbest possible point-only baseline: LoRA-adapted SAM encoder + semantic
decoder trained with nothing but per-point cross-entropy. No prototypes, no
teacher/student, no SAM prompt masks, no pseudo labels, no structural loss.
"""
from base import Config

CONFIG = Config(experiment="E1")

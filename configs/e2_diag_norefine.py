"""DIAGNOSTIC — E2 checkpoint evaluated WITHOUT prototype refinement.

Same as E2 (point-derived prototypes) but with use_prototypes=False so the
eval-time prototype refine step is skipped. Purpose: isolate whether the
phantom-class hallucinations in E2@10 predictions come from the refinement
step at eval time or from the decoder itself (trained with refine-consistency
distillation).
"""
from dataclasses import replace

from e2_prototypes import CONFIG as E2

CONFIG = replace(E2, experiment="E2_noRefine", use_prototypes=False)

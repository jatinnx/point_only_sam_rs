"""E5 — E4 + negative prompt calibration.

When decoding a class's SAM binary mask, points of competing classes (nearest
ones first) are supplied as negative prompts, giving SAM explicit
competing-class evidence. Particularly useful for visually similar
remote-sensing classes.
"""
from dataclasses import replace

from e4_proto_reg import CONFIG as E4

CONFIG = replace(E4, experiment="E5", use_negative_prompts=True)

"""Negative prompt sampling for per-class SAM mask decoding."""
import random


class NegativePromptSampler:
    """For a target class, returns (positive points, negative points).

    Negatives are points of competing classes, chosen as the ones *nearest* to
    the target class's own points first (plan.txt Step 13: "select
    nearby/conflicting points first") — most informative for visually similar
    remote-sensing classes."""

    def __init__(self, max_negative_points: int = 8):
        self.max_negative_points = max_negative_points

    def sample(self, points, target_class: int, use_negative: bool = True):
        pts = points.detach().cpu().tolist() if hasattr(points, "detach") else points.tolist()
        pos = [(float(x), float(y)) for x, y, c in pts if int(c) == int(target_class)]
        if not use_negative or not pos:
            return pos, []
        others = [(float(x), float(y), int(c)) for x, y, c in pts
                  if int(c) != int(target_class)]
        if not others:
            return pos, []
        # distance from each negative to the nearest positive point
        ranked = sorted(others, key=lambda o: min((o[0] - px) ** 2 + (o[1] - py) ** 2
                                                  for px, py in pos))
        neg = [(x, y) for x, y, _ in ranked[:self.max_negative_points]]
        return pos, neg

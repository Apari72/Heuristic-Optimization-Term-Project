"""Food-group diversity mechanisms (handout p.5).

Three options are described in the handout:
  A -- Extra objective (4-objective problem)
  B -- Penalty term R += alpha / max(1, distinct_group_count)
  C -- Hard constraint: distinct group count >= 4 enforced at decode time

We implement B and C and let the experiment runner pick. Option A is
intentionally not implemented because we lock the problem to 3 objectives
(preference + cost + co2) per the project plan.
"""

from __future__ import annotations

from enum import Enum
from typing import Iterable

from config import DIVERSITY_ALPHA, DIVERSITY_HARD_MIN_GROUPS


class DiversityMode(str, Enum):
    OFF = "off"           # no diversity treatment
    PENALTY = "penalty"   # Option B
    HARD = "hard"         # Option C


def diversity_penalty(distinct_groups: int, alpha: float = DIVERSITY_ALPHA) -> float:
    """Option B: alpha / max(1, distinct_group_count). Smaller value = better."""
    return alpha / max(1, distinct_groups)


def passes_hard_constraint(distinct_groups: int,
                           min_groups: int = DIVERSITY_HARD_MIN_GROUPS) -> bool:
    """Option C: True if the menu has at least `min_groups` distinct groups."""
    return distinct_groups >= min_groups


def count_distinct_groups(group_ids: Iterable[int]) -> int:
    return len(set(group_ids))

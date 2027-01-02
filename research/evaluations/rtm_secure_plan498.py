"""Optimize all continuations subject to no possible silent wrong commit.

A successful R does not separate cascading updates from SET NULL. As long
as any positive-mass hypothesis can leave a null reference, no bare K is
allowed there. P can still confirm a linked reference before its forced K.
"""

from functools import lru_cache

from rtm_order_dp498 import ALL, PAIRS, actions, branch, length


def safe_actions(node: str, stage: int, w) -> str:
    """Use observational support, even when a previous error lost the reward."""
    if stage not in (0, 1) or len(w) != len(PAIRS):
        raise ValueError("invalid stage or weight vector")
    if node == "renamed" and any(
        mass > 0 and pair[stage] == "S" for pair, mass in zip(PAIRS, w, strict=True)
    ):
        return "MP"
    return actions(node)


@lru_cache(maxsize=32768)
def _values(node, stage, left, w, valid):
    scores = []
    for act in safe_actions(node, stage, w):
        events = {}
        for i, mass in enumerate(w):
            if mass:
                fragment, next_node, correct = branch(node, act, PAIRS[i][stage])
                if not correct:
                    raise RuntimeError("unsafe commit in feasible action set")
                # Equal observations must share their next action.
                group = events.setdefault((fragment, next_node), [0] * len(PAIRS))
                group[i] = mass
        score = 0
        for (fragment, next_node), group in events.items():
            cost = length(fragment)
            score -= min(left, cost) * sum(group)
            if cost > left:
                continue
            if next_node == "end" and stage == 1:
                score += 100 * sum(m for i, m in enumerate(group) if valid & (1 << i))
            elif left > cost:
                nxt, s = ("start", 1) if next_node == "end" else (next_node, stage)
                score += max(_values(nxt, s, left - cost, tuple(group), valid))
        scores.append(score)
    return tuple(scores)


def safe_plan(node, stage, left, w, valid=ALL) -> tuple[int, ...]:
    """Return unnormalized future utilities in safe_actions order."""
    weights = tuple(w)
    if (
        type(left) is not int
        or left < 1
        or type(valid) is not int
        or not 0 <= valid <= ALL
    ):
        raise ValueError("invalid budget or validity mask")
    if not any(weights) or any(type(x) is not int or x < 0 for x in weights):
        raise ValueError("nonnegative integer weights with positive total required")
    return _values(node, stage, left, weights, valid)

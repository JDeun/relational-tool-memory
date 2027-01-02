"""Exact finite-horizon control of two migrations with only SQL feedback.

Each branch ends at a decision or at the end of a transaction. Worlds that
produce the same observation share one continuation policy, including when
their actual final rows differ. The objective counts only future rewards.
"""

from functools import lru_cache
from itertools import product

MODES = "CDIS"
PAIRS = tuple(product(MODES, repeat=2))
ALL = (1 << len(PAIRS)) - 1
_ACTIONS = {"start": "RBM", "retry": "RB", "renamed": "KMP"}


def actions(node: str) -> str:
    return _ACTIONS[node]


def branch(node: str, action: str, mode: str) -> tuple[str, str, bool]:
    """Return the visible fragment, next node and absence of a wrong commit."""
    if action not in tuple(actions(node)) or mode not in tuple(MODES):
        raise ValueError((node, action, mode))
    if node == "renamed":
        if mode == "I":
            raise ValueError("immediate rejection precludes successful rename")
        if action == "M":
            return "MK", "end", True
        if action == "K":
            return ("K!MK" if mode == "D" else "K"), "end", mode != "S"
        return {"C": "PcK", "D": "PdMK", "S": "PsMK"}[mode], "end", True
    if action == "B":
        return "BMXK", "end", True
    if action == "M":
        return ("MRK", "end", True) if mode == "D" else ("M!", "retry", True)
    return ("R!BMXK", "end", True) if mode == "I" else ("R", "renamed", True)


def length(fragment: str) -> int:
    return sum(ch.isupper() for ch in fragment)


@lru_cache(maxsize=32)
def _partition(node, stage, action):
    # Never partition by the hidden correctness flag. E.g. K in C and S is
    # the same observation even though S has lost the completion reward.
    groups = {}
    for i, pair in enumerate(PAIRS):
        if node == "renamed" and pair[stage] == "I":
            continue
        text, nxt, correct = branch(node, action, pair[stage])
        next_node, next_stage = ("start", stage + 1) if nxt == "end" else (nxt, stage)
        key = (text, next_node, next_stage)
        indices, wrong = groups.setdefault(key, ([], 0))
        indices.append(i)
        if not correct:
            groups[key] = (indices, wrong | (1 << i))
    return tuple(
        (text, n, s, tuple(indices), wrong)
        for (text, n, s), (indices, wrong) in groups.items()
    )


def _checked(node, stage, weights, valid):
    w = tuple(weights)
    if stage not in (0, 1) or not (0 <= valid <= ALL) or len(w) != len(PAIRS):
        raise ValueError("bad controller dimensions")
    if not any(w) or any(type(x) is not int or x < 0 for x in w):
        raise ValueError("positive total mass and nonnegative integer weights required")
    if node == "renamed" and any(
        x and pair[stage] == "I" for x, pair in zip(w, PAIRS, strict=True)
    ):
        raise ValueError("condition on successful rename before choosing a follow-up")
    return w


def _filter(w, indices):
    conditioned = [0] * len(PAIRS)
    for i in indices:
        conditioned[i] = w[i]
    return tuple(conditioned)


def advance(node, stage, action, fragment, weights, valid=ALL):
    """Condition on a full visible fragment. Do not call for a truncated tail."""
    w = _checked(node, stage, weights, valid)
    for text, n, s, indices, wrong in _partition(node, stage, action):
        if text == fragment:
            child = _filter(w, indices)
            if any(child):
                return n, s, child, valid & ~wrong
    raise ValueError("zero-probability observation")


@lru_cache(maxsize=32768)
def _solve(node, stage, left, w, valid, probe):
    values = []
    for action in actions(node) if probe else actions(node).replace("P", ""):
        utility = 0
        for text, n, s, indices, wrong in _partition(node, stage, action):
            mass = sum(w[i] for i in indices)
            if not mass:
                continue
            cost = length(text)
            utility -= mass * min(cost, left)
            if left < cost:
                continue
            if wrong:
                utility -= 12 * sum(w[i] for i in indices if wrong & (1 << i))
            kept = valid & ~wrong
            if s == 2:
                utility += 100 * sum(w[i] for i in indices if kept & (1 << i))
            elif left > cost:
                # Maximize *after* summing over indistinguishable worlds.
                utility += max(
                    _solve(n, s, left - cost, _filter(w, indices), kept, probe)
                )
        values.append(utility)
    return tuple(values)


def plan(node, stage, left, weights, valid=ALL, probe=True) -> tuple[int, ...]:
    """Weighted utility numerators in actions(node) order, without normalization."""
    if type(left) is not int or left < 1:
        raise ValueError("positive call budget required")
    return _solve(
        node, stage, left, _checked(node, stage, weights, valid), valid, probe
    )

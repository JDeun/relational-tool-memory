"""Audit controller values from sensor histories, one SQL command at a time.

The evaluator never uses the true deployment pair, final database, migration
simulator, trained policy or the decision solver. A population member records
the two possible modes, integer mass and whether both jobs can still succeed.
"""

import re
from functools import lru_cache
from itertools import product

_WITNESS = ("RPc", "RPd", "R!", "RPs")
_PAIRS = tuple(product("CDIS", repeat=2))
_CHOICES = {"start": "RBM", "retry": "RB", "renamed": "KMP"}
_METHODS = ("direct", "direct_wrong", "no_probe", "recent", "pooled")


@lru_cache(maxsize=2)
def _priors(calibration):
    table = {}
    for profile, old, first, second in calibration:
        pair = _WITNESS.index(first) * 4 + _WITNESS.index(second)
        for source in (old, None):
            hist = table.setdefault((profile, source), [1] * 16)
            hist[pair] += 2
        latest = [1] * 16
        latest[pair] = 97
        table[profile, old, "recent"] = latest
    return {
        key: tuple((p, w, True) for p, w in zip(_PAIRS, counts, strict=True))
        for key, counts in table.items()
    }


def _actions(node, probe):
    if node.startswith("."):
        return node[1]  # forced recovery, exactly one command
    if node == "renamed" and not probe:
        return "KM"
    return _CHOICES[node]


def _command(node, action, mode):
    # Returns observable token, new control state and wrong-commit indicator.
    # A dot prefixes the remaining mandatory commands in a recovery path.
    if node.startswith("."):
        return action, ("done" if len(node) == 2 else "." + node[2:]), False
    if node in ("start", "retry"):
        if action == "B":
            return "B", ".MXK", False
        if action == "M":
            return ("M", ".RK", False) if mode == "D" else ("M!", "retry", False)
        return ("R!", ".BMXK", False) if mode == "I" else ("R", "renamed", False)
    if action == "M":
        return "M", ".K", False
    if action == "P":
        return "P" + mode.lower(), (".K" if mode == "C" else ".MK"), False
    return ("K!", ".MK", False) if mode == "D" else ("K", "done", mode == "S")


def _children(rows, node, stage, action):
    # Belief split only by visible signal. An invisible wrong accepted commit
    # affects reward but is never revealed to the continuing controller.
    groups = {}
    reward = 0
    for pair, mass, alive in rows:
        token, nxt, bad = _command(node, action, pair[stage])
        reward -= mass * (1 + 12 * bad)
        ok = alive and not bad
        j = stage
        if nxt == "done":
            j += 1
            nxt = "start"
            if j == 2 and ok:
                reward += 100 * mass
        key = (token, nxt, j)
        groups.setdefault(key, []).append((pair, mass, ok))
    return reward, groups


@lru_cache(maxsize=32768)
def _values(rows, node, stage, left, probe):
    scores = []
    for a in _actions(node, probe):
        current, groups = _children(rows, node, stage, a)
        if left > 1:
            for (_, nxt, j), part in groups.items():
                if j < 2:
                    current += max(_values(tuple(part), nxt, j, left - 1, probe))
        scores.append(current)
    return tuple(scores)


def _audit(tape, rows, left, probe):
    node, stage = "start", 0
    for move, q in zip(tape["moves"], tape["values"], strict=True):
        if not left or stage == 2 or move[:3] != [node, stage, left]:
            raise ValueError("decision outside the observed budget or stage")
        actual, fragment = move[3:]
        scores = _values(rows, node, stage, left, probe)
        if not all(type(v) is int for v in q) or tuple(q) != scores:
            raise ValueError("incorrect integer utility vector")
        if actual != _actions(node, probe)[scores.index(max(scores))]:
            raise ValueError("action differs from first maximizing legal choice")
        tokens = re.findall(r"[A-Z][!cds]?", fragment)
        if not tokens or "".join(tokens) != fragment:
            raise ValueError("malformed command trace")
        for i, token in enumerate(tokens):
            if not left or stage == 2 or (i > 0 and not node.startswith(".")):
                raise ValueError("extra command beyond a decision boundary")
            a = node[1] if i else actual
            _, children = _children(rows, node, stage, a)
            (_, node, stage), part = next_child(children, token)
            rows = tuple(part)
            left -= 1
        if left and node.startswith("."):
            raise ValueError("unfinished mandatory recovery sequence")
    if left and stage != 2:
        raise ValueError("decision transcript ended early")


def next_child(children, token):
    matches = [(key, part) for key, part in children.items() if key[0] == token]
    if len(matches) != 1:
        raise ValueError("unexpected or ambiguous observed command")
    return matches[0]


def validate(row, calibration):
    """Verify all recorded direct paths using only the earlier sensor journal."""
    bank = _priors(tuple(map(tuple, calibration)))
    _, profile, h, cap, *_ = row["item"]
    old = row["old"]
    if old != _WITNESS[h]:
        raise ValueError("inconsistent initial witness")
    mistaken = _WITNESS[(h + 1) % 4]
    for method in _METHODS:
        key = (profile, old)
        if method == "recent":
            key = (profile, old, "recent")
        elif method == "pooled":
            key = (profile, None)
        elif method == "direct_wrong":
            key = (profile, mistaken)
        _audit(row["tapes"][method], bank[key], cap, method != "no_probe")

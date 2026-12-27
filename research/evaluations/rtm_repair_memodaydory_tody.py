"""TODY. Minimal partial reads and sufficient states for changing the branch prior."""

import json
from fractions import Fraction as F

import rtm_repair_memodaydory_shortwing as s


def score(k, x, y):
    return k * x + (16 - k) * y


def decide(k, x, y):
    return (score(k, x, y) or x) > 0


def cost(k, idx):
    table = {}
    for obs in s.OBS:
        table.setdefault(obs[idx], set()).add(decide(k, *obs))
    return 1 + F(sum(len(t) > 1 for t in table.values()), 4)


def states(mapping):
    count = len(set(mapping.values()))
    return {
        "states": count,
        "bits": {str(n): (count**n - 1).bit_length() for n in (1, 2, 8, 64)},
    }


def study():
    rows = []
    answers = {obs: tuple(decide(k, *obs) for k in range(17)) for obs in s.OBS}
    scores = {obs: tuple(score(k, *obs) for k in range(17)) for obs in s.OBS}
    classes = sorted(set(answers.values()))
    code = {obs: classes.index(t) for obs, t in answers.items()}
    for k in range(17):
        left = cost(k, 0)
        right = cost(k, 1)
        rows.append(
            {
                "p": str(F(k, 16)),
                "left": str(left),
                "right": str(right),
                "best": str(min(left, right)),
            }
        )
    changes = cases = 0
    for index, obs in enumerate(s.OBS):
        for old in range(17):
            for new in range(17):
                changes += answers[obs][old] != answers[obs][new]
                cases += 1
                for k in (old, new, old, new):
                    assert classes[code[obs]][k] == bool(s.rule(k, 1) & (1 << index))
                    assert scores[obs][k] == score(k, *obs)
    return {
        "rows": rows,
        "answers": states(answers),
        "scores": states(scores),
        "cases": cases,
        "changes": changes,
        "restored": True,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

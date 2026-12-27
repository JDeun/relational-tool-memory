"""STONEPARTRIDGE. Reconstruct only the set of outcomes supported by a collected log."""

import json
from fractions import Fraction as Q
from math import gcd

import rtm_repair_memodaydory_rockthrush as r
from rtm_repair_memodaydory_rockthrush import d


def possible(plan, log):
    paths = {(d.P, plan.budget, 0, 0)}
    for i, (y, z) in enumerate(log):
        new = set()
        for p, b, a, answers in paths:
            ask = plan.policy[i, p, b, y]
            for value in (0,) if not ask else (z,) if z else d.Y:
                nxt, _, answer, q = d.branch(p, y, value)
                new.add(
                    (nxt, b - ask, a | (ask << i), (answers << 1) + int(answer > 0))
                )
        paths = new
    return [(a, answers, tuple(k // gcd(*q) for k in q)) for _, _, a, answers in paths]


def summary(plan, edit):
    stats = dict.fromkeys(
        (
            "same",
            "schedule",
            "answers",
            "state",
            "all",
            "trajectory",
            "different_but_unique",
            "extra",
            "extra_unique_answers",
            "extra_unique_both",
        ),
        0,
    )
    hist = {}
    total = 0
    for log, q in r.logs(plan, edit):
        mass = sum(q)
        total += mass
        obs = sum(1 << i for i, (_, z) in enumerate(log) if z)
        outcomes = possible(plan, log)
        actions, answers, states = map(set, zip(*outcomes, strict=True))
        key = f"{len(actions)},{len(answers)},{len(states)}"
        hist[key] = hist.get(key, 0) + mass
        need = any(a & ~obs for a in actions)
        stats["same"] += mass * (actions == {obs})
        stats["schedule"] += mass * (len(actions) == 1)
        stats["answers"] += mass * (len(answers) == 1)
        stats["state"] += mass * (len(states) == 1)
        stats["trajectory"] += mass * (len(actions) == len(answers) == 1)
        stats["all"] += mass * (len(set(outcomes)) == 1)
        stats["different_but_unique"] += mass * (
            len(answers) == len(actions) == 1 and actions != {obs}
        )
        stats["extra"] += mass * need
        stats["extra_unique_answers"] += mass * (need and len(answers) == 1)
        stats["extra_unique_both"] += mass * (
            need and len(answers) == len(actions) == 1
        )
    assert total == d.SCALE**plan.n
    return {
        "histogram": {k: str(Q(v, total)) for k, v in hist.items()},
        **{k: str(Q(v, total)) for k, v in stats.items()},
    }


def study():
    plan = d.Plan()
    return {str(k + 1): summary(plan, k) for k in r.EDITS}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))

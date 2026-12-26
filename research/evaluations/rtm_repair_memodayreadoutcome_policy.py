"""R9579. Separate the effect of probing a replica from choosing a stronger action."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayboost_data as b
import rtm_repair_memodaywriter_data as w
from rtm_prefix_locks import PINS
from rtm_repair_memodayresolve_policy import choose

REG = "5af3996b7bd56b509cd32dc06e49bafe22cfd3f0"
NAMES = ("policy", "score", "verify")
RULES = ("hard", "rounded", "prior", "freshHard", "last", "hardUnseen", "hardSeen")
READERS = (0, 3, 4, 5, 6)


def file(n, label):
    if n not in range(9579, 9582) or label != NAMES[n - 9579]:
        raise ValueError("Unexpected recheck stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreadoutcome-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9579]), PINS[n])


def routes(bank):
    dp, fresh = [
        choose(bank["old"], *(bank[k][..., arm, :] for k in ("site", "reply", "prob")))
        for arm in (4, 0)
    ]
    hard, rounded, prior, _, last = dp["ticks"]
    visited = dp["groups"] != 0
    if (fresh["groups"] >= 3).any() or not ((fresh["groups"] != 0).sum(-1) == 8).all():
        raise ValueError("Fresh controls require eight distinct sites")
    return np.stack(
        [
            hard,
            rounded,
            prior,
            fresh["ticks"][0],
            last,
            np.where(visited, rounded, hard),
            np.where(visited, hard, rounded),
        ]
    )


def report():
    return {
        "run": 9579,
        "registration": REG,
        "sources": [PINS[k] for k in (9551, 9571)],
        "rules": RULES,
        "layout": "Two panels with seven policies using recorded SQL transcripts only. No outcome or label input.",
    }, {"ticks": np.stack([routes(w.read(9551)), routes(b.read(9571))])}


if __name__ == "__main__":
    io.save(file(9579, "policy"), *report())

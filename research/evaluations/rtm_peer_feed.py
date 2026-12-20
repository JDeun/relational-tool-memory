"""R6033. Enumerate the possible role updates after diagnosing a failed round trip."""

import json
from itertools import product

import numpy as np
import rtm_blind_observe as obs

d = obs.d
p = d.policy
REG = "159a1f42f435c565263af390b1dcb8d9528707c7"
DEST = d.file(6033, "peer-feed")
COUNT = 17 * 4 * 2


def table():
    # m = signed excess hits / 9. Cover every possible history; no test labels.
    cases = np.array(list(product(range(-8, 9), range(4), (-1, 1))))
    m, hist, event = cases.T
    c = 2 * p.Q[hist] - 1
    evidence = np.array([[-1], [1]]) * c * event
    post = (m / 9 + evidence) / (1 + m / 9 * evidence)
    axes = np.stack([post, np.broadcast_to(event, post.shape)], -1)
    if not np.isfinite(axes).all() or np.any(abs(axes) > 1):
        raise ValueError("Invalid posterior")
    # Existing frozen replay harness expects 192 entries. Ignore repeated rows.
    return cases, axes[:, np.arange(192) % COUNT]


def report():
    base = d.io.load(obs.prior.DEST, d.PINS[6005])
    prior = json.loads(obs.prior.DEST.read_text())
    cases, axes = table()
    result = {"prompts": base["prompts"], "cases": cases}
    for name in d.feed.MODELS:
        result[name + "_directions"] = base[name + "_directions"]
        result[name + "_axes"] = axes
    return {
        "run": 6033,
        "registration": REG,
        "models": d.feed.MODELS,
        "source": d.PINS[6005],
        "revisions": prior["revisions"],
        "layout": "Case: signed excess hits, q index, event. Axes: first diagnosis AB/BA, case, role/event. Last 56 cases are padding.",
    }, result


if __name__ == "__main__":
    d.io.save(DEST, *report())

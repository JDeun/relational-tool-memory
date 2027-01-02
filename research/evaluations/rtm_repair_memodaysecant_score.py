"""R9153. Look explicitly for sign reversals after removing common responses."""

import numpy as np
import rtm_repair_memodaysecant_data as data
from rtm_repair_memodayreflect_fit import labels


def grade(v, targets):
    f = v["axis"][:, None]
    d = v["delta"]
    tie = (f == 0) | (d == 0) | (v["positive"] == 0) | (v["negative"] == 0)
    zero = tie.sum((-2, -1))
    nonpositive = (f * d <= 0).sum((-2, -1))
    actions = v["actions"]
    disagree = (actions[:, :, 1] != actions[:, :, 2]).sum((2, 3, 4))
    required = v["sign"][..., None] * (2 * targets[:, None].astype(int) - 1) > 0
    ok = actions == required[:, None, None]
    hits = ok.sum((3, 4, 5))
    both = ok.all(3).sum((-2, -1))
    identical = actions[:, :, :, 0] == actions[:, :, :, 1]
    by_report = ok.sum(3)
    diff = by_report[:, :, 0] - by_report[:, :, 2]
    same_delta = (identical[:, :, 0] * diff).sum((-2, -1))
    other_delta = ((~identical[:, :, 0]) * diff).sum((-2, -1))
    delta = (by_report[:, :, 1] - by_report[:, :, 2]).reshape(2, 2, 32, 8).sum(-1)
    intervals = []
    for k in range(2):
        draw = np.random.default_rng(915305 + k).integers(32, size=(4096, 32))
        samples = delta[k][:, draw].sum(-1)
        intervals.append(np.quantile(samples, [0.025, 0.975], axis=1).T)
    return {
        "hits": hits,
        "both": both,
        "same": identical.sum((-2, -1)),
        "disagree": disagree,
        "nonpositive": nonpositive,
        "ties": zero,
        "exact": np.asarray(not (nonpositive.any() or zero.any() or disagree.any())),
        "ci": np.stack(intervals),
        "sameDelta": same_delta,
        "otherDelta": other_delta,
    }


def report():
    return {
        "run": 9153,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9119, 9144, 9152)],
        "seeds": [915305, 915306],
        "layout": "For each panel and penalty, count actions that differ after removing common response vs direct sign. Decompose ordinary internal minus direct hits by whether the two institutions got the same decision. Exact only if all four cells have no tie, nonpositive product, or disagreement.",
    }, grade(data.read(9152), np.stack([labels(), data.second.labels()]))


if __name__ == "__main__":
    data.io.save(data.file(9153, "score"), *report())

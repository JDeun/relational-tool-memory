"""Intervene on the input setting that best reduces future prediction variance."""

import json
from itertools import product
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_mossybankchat as echo

SEEDS = range(207501001, 207501005)
ROWS = np.array(list(product((0, 1), repeat=6)))
DESIGN = echo.matrix(ROWS)
GRAM = DESIGN.T @ DESIGN / len(ROWS)


def reduce(w):
    p = DESIGN @ w
    change = w * (DESIGN - p[:, None])
    return ((change @ GRAM) * change).sum(1) / (p * (1 - p))


def design(seed, start, ask):
    w = start
    X = []
    y = []
    for j in range(8):
        value = reduce(w)
        best = np.flatnonzero(value >= value.max() - 1.0e-14)[0]
        X.append(ROWS[best])
        y.append(echo.listen(ask, j, ROWS[best]))
        w = echo.add(w, DESIGN[best], y[-1])
    return np.asarray(X), np.asarray(y)


def versions(w, old, X, y):
    prior = 0.6 * old + 0.4 / 13.0
    q = echo.matrix(X[:1])[0]
    likelihood = np.where(y[0], q, 1.0 - q)
    inverse = (1.0 - likelihood) / likelihood
    after = w * inverse
    after /= after.sum()
    restored = after / inverse
    restored /= restored.sum()
    replay = restored * inverse
    replay /= replay.sum()
    changed = y.copy()
    changed[0] ^= 1
    check = echo.refit(X, changed, prior)
    for state, test in ((after, check), (restored, w), (replay, check)):
        np.testing.assert_allclose(state, test, atol=1.0e-13, rtol=0.0)
    return {"corrected": after, "undo": restored, "reapply": replay}


def trial(seed, k, trained, r, n=256):
    first, second, extra = {}, {}, {}
    random = echo.trial(seed, k, trained, r, n, tape=first)
    raw = echo.reviewed
    port = echo.sensors.audit

    def send(x, idx, actions):
        reply = port(x, idx, actions)
        flag = x.task.flag[idx]
        extra["profile"] = [
            int(((flag == i) & (reply == j) & (actions == 1)).sum())
            for i, j in product((0, 1), repeat=2)
        ]
        return reply

    score = echo.head.a.c.b.a.report

    def revise(*args):
        old, pred, ctrl, X, y = raw(*args)
        ctrl.update(versions(pred, old, X, y))
        extra["movement"] = int(np.rint(abs(ctrl["corrected"] - pred).sum() * 1e6))
        return old, pred, ctrl, X, y

    def compare(target, groups, pred, **kw):
        if "protected" in pred:
            np.testing.assert_array_equal(pred["undo"], pred["protected"])
            np.testing.assert_array_equal(pred["corrected"], pred["reapply"])
            extra["modified"] = int(
                np.count_nonzero(pred["corrected"] != pred["protected"])
            )
            pred["randomcheck"] = first["pick"]
        return score(target, groups, pred, **kw)

    with (
        patch.object(echo.sensors, "audit", send),
        patch.object(echo, "reviewed", revise),
        patch.object(echo.head.a.c.b.a, "report", compare),
    ):
        result = echo.trial(seed, k, trained, r, n, design, second)
    assert random["info"]["echo"][:5] == result["info"]["echo"][:5]
    assert random["scores"]["protected"][0] == result["scores"]["randomcheck"][0]
    result["info"]["design"] = (
        echo.mixture.shared(first, second)
        + [extra["modified"]]
        + random["info"]["echo"][5:7]
        + random["info"]["signals"][4:6]
    )
    result["info"]["profile"] = extra["profile"] + [extra["movement"]]
    assert sum(extra["profile"]) == result["info"]["signals"][5]
    return result


def batch(seed):
    trained = echo.head.a.c.fit(seed + 50)
    rate = echo.sensors.learn(seed)
    return [
        list(echo.head.d.WIDTH),
        [trial(seed + 100 * k, k, trained, rate) for k in range(8)],
    ]


def study(seeds):
    return [batch(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

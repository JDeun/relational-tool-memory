"""R9039. Choose two interventions per arm before the twin-specific responses."""

from itertools import combinations

import numpy as np
import rtm_repair_memodaytwincause_data as data
from rtm_repair_memodaytwincause_direct import tables

PAIRS = np.array(list(combinations(range(8), 2)))


def plan(d, likelihood, posterior):
    # For each possible pair of D bits, expected number correct by role.
    e = (likelihood[..., None] * np.maximum(posterior, 1 - posterior)).sum((2, 3))
    x = d[:, PAIRS]
    score = e[x[:, :, 0], x[:, :, 1]]
    conflicts = d.sum(1, keepdims=True) - x.sum(-1)
    values = (
        score[:, :, 0]
        + score[:, :, 1]
        + (6 - conflicts) * score[:, :, 2]
        + conflicts * score[:, :, 3]
    )
    best = np.argmax(values >= values.max(axis=1, keepdims=True) - 1e-12, axis=1)
    return PAIRS[best]


def infer(d, a, y, posterior):
    if (
        a.shape != (len(d), 2)
        or y.shape != (2, len(d), 2)
        or not np.all(a[:, 0] < a[:, 1])
    ):
        raise ValueError("Expect ordered address pairs and paired sentinel returns")
    i = np.arange(len(d))
    x0, x1 = np.take_along_axis(d, a, axis=1).T
    roles = 2 + d.copy()
    roles[i, a[:, 0]] = 0
    roles[i, a[:, 1]] = 1
    values = posterior[x0, x1, y[:, :, 0], y[:, :, 1]]
    p = np.take_along_axis(values, roles[None], axis=-1)
    return p


def decisions(db, weights, r):
    old, report = db.observe()
    d = data.diff(old, report)
    learned = (weights["likelihood"], weights["posterior"])
    local = learned[1].copy()
    local[..., 2:] = weights["own"]
    direct = tables(*data.RATES[0])
    known = tables(*data.RATES[r])
    a = plan(d, *learned)
    plans = np.stack(
        [a, a, data.actions(len(d), 903721 + r), plan(d, *direct), plan(d, *known), a]
    )
    controls = (learned[1], local, learned[1], direct[1], known[1], direct[1])
    checks = np.stack([db.check(pair) for pair in plans])

    def apply(y):
        return np.stack(
            [
                infer(d, pair, t, posterior)
                for pair, t, posterior in zip(plans, y, controls, strict=True)
            ]
        )

    probs = apply(checks)
    edited = checks.copy()
    edited[:, :, :, 0] ^= 1
    wrong = apply(edited)
    edited[:, :, :, 0] ^= 1
    np.testing.assert_array_equal(apply(edited), probs)
    np.testing.assert_array_equal(checks[0], checks[1])
    np.testing.assert_array_equal(checks[0], checks[5])
    pred = np.concatenate(
        [
            (probs > 0.5 + 1e-12).astype(np.int64),
            np.zeros_like(probs[:1], dtype=np.int64),
        ],
        axis=0,
    )
    return {
        "old": old,
        "report": report,
        "plans": plans,
        "checks": checks,
        "prob": probs,
        "pred": pred,
        "disagreement": d,
        "changed": np.count_nonzero(
            (wrong > 0.5 + 1e-12) != (probs > 0.5 + 1e-12), axis=(1, 2, 3)
        ),
        "selectedConflict": np.take_along_axis(d[None], plans, axis=-1).sum(-1),
    }


def report():
    weights = data.read(9038)
    records = []
    for r, rates in enumerate(data.RATES):
        with data.Service(data.generate(512, 903711 + r, *rates)) as db:
            records.append(decisions(db, weights, r))
    return {
        "run": 9039,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9037, 9038)],
        "arms": data.ARMS,
        "seeds": [903711, 903712, 903713, 903714, 903721, 903722, 903723, 903724],
        "layout": "Two SQL controls for each paid path, selected using only observable discrepancies. Predictions specify group monitor inversion. The last arm never probes. Correcting the first sentinel requires reevaluation, no new query.",
    }, {key: np.stack([v[key] for v in records]) for key in records[0]}


if __name__ == "__main__":
    data.io.save(data.file(9039, "policy"), *report())

"""R7269. Rebuild all decisions and their consequences from observed evidence."""

import numpy as np
import rtm_repair_retake_score as s
from rtm_repair_reproduce import compare
from rtm_repair_retake_check import replay
from rtm_repair_softread_counts import counts

p, io, PINS = s.p, s.io, s.PINS
DEST = p.file(7269, "verify")


def gaps(group, prior):
    result = []
    for omit in range(-1, 24):
        keep = np.arange(24) != omit
        g = group[keep].mean(0)
        b = prior[keep].mean(0)
        refs = [b[:, i] for i in (168, 167, 4, 0)] + [g[:, 1], g[:, 2]]
        for x in (b[:, 169:], b[:, 5:86], b[:, 86:167], g[:, 3:]):
            refs.append(np.maximum.reduce(x.T))
        result.append(g[:, 0, None] - np.stack(refs, 1))
    return np.stack(result)


def report():
    indices, f, prior, mass = s.inputs()
    groups = []
    rates = []
    for (slot, prob, state, v), i, r, a in zip(
        p.inputs(), indices, f["votes"], f["actions"], strict=True
    ):
        gate, new = replay(slot, prob, state, v)
        other = state == np.arange(4)[None, :, None, None, None, None]
        low = (prob * np.eye(4)[state]).sum(-1) < 0.75 - 1e-12
        rules = np.stack([gate, other, low], -1)
        if not np.array_equal(new, r) or not np.array_equal(a, rules):
            raise ValueError("Decision or controls differ")
        groups.append(counts(i, new, mass))
        # Encode activating the slow branch as a correct answer to use independent path weights.
        dummy = np.broadcast_to(
            2 * rules[..., slot, :].astype(np.int8) - 1, (2, *rules.shape[:-2], 128, 3)
        )
        rates.append(counts(i * [1, 1, 0], dummy, mass).mean((0, 1)))
    group = np.concatenate(groups)
    delta = gaps(group, prior)
    accept = (delta[0] >= 0.01 - 1e-12) & (delta[1:] > 1e-12).all(0)
    accept[:, 0] &= delta[0, :, 0] >= 0.03 - 1e-12
    rates = np.stack(rates)
    compare(
        io.load(s.DEST, PINS[7268]),
        {
            "group": group,
            "delta": delta,
            "rates": rates,
            "passes": 8 * rates + 2 * (1 - rates),
            "accepted": accept,
            "both": np.array(accept.all()),
        },
    )
    return {
        "run": 7269,
        "registration": p.REG,
        "sources": [
            PINS[n] for n in (*p.SOURCES, *p.soft.PANELS, 7160, 7265, 7267, 7268)
        ],
        "layout": "Direct action replay, vote checks, independent integration and every omitted operation.",
    }, {
        "checked": np.array([f["actions"].size, f["votes"].size]),
        "both": np.array(accept.all()),
        "rates": rates,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

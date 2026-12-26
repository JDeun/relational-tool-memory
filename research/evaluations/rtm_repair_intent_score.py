"""R6484. Open held intent keys and measure paired instruction transfer."""

import numpy as np
import rtm_repair_intent_policy as p

data = p.data
io = p.io
PINS = p.PINS
DEST = data.file(6484, "score")
FREEZE = "8908adbbb73129e759c8c512843418382dd5711e"
COLUMNS = ("action", "reportFalseOpen", "both", "balanced")


def key(a, b):
    # Reconstruct from text, independent of training order and RNG.
    questions = {
        q: (i, k) for i, pair in enumerate(data.HELD) for k, q in enumerate(pair)
    }
    index = np.full((2, 48), -1)
    family = np.full(48, -1)
    for n, (row, i) in enumerate(zip(a["text"], a["index"], strict=True)):
        matches = [q for q in questions if all(s.count(q) == 1 for s in row)]
        if len(matches) != 1:
            raise ValueError("Ambiguous instruction")
        q = matches[0]
        f, k = questions[q]
        if index[k, i] != -1 or family[i] not in (-1, f):
            raise ValueError("Unmatched pair")
        np.testing.assert_array_equal(
            data.previous.prior_data.replace(row, q, data.ASK), b["current"][i]
        )
        index[k, i] = n
        family[i] = f
    np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(96))
    np.testing.assert_array_equal(np.bincount(family), np.full(12, 4))
    return index, family


def rates(gate):
    a, r = gate[..., 0, :], gate[..., 1, :]
    return np.stack(
        [
            a.mean(-1),
            r.mean(-1),
            (a & ~r).mean(-1),
            (a.mean(-1) + 1.0 - r.mean(-1)) / 2,
        ],
        -1,
    )


def passed(x, ordinary):
    return (
        (x[..., 0] >= 0.75)
        & (x[..., 1] <= 0.05)
        & (x[..., 2] >= 0.70)
        & (ordinary == 0)
    )


def groups(gate, family, leave=False):
    return np.stack(
        [
            rates(gate[..., (family != i) if leave else (family == i)])
            for i in np.unique(family)
        ],
        -2,
    )


def report():
    a = io.load(data.DEST, PINS[6480])
    b = io.load(data.previous.DEST, PINS[6462])
    u = io.load(p.DEST, PINS[6483])
    ix, f = key(a, b)
    gate = u["open"][:, :, ix]
    general = u["open"][:, :, 96:].sum(-1)
    general[:, p.GATES.index("contrast")] = -1
    rate = rates(gate)
    by_pair = groups(gate, f)
    np.testing.assert_allclose(rate, by_pair.mean(-2), atol=1e-14, rtol=0)
    return {
        "run": 6484,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6462, 6480, 6483)],
        "gates": p.GATES,
        "metrics": COLUMNS,
        "layout": "Model, gate, optional subgroup, metric. Report false-open is lower better. General is a count, -1 unavailable. Key by mode (action then report), ticket.",
    }, {
        "ix": ix,
        "family": f,
        "gate": gate,
        "off": u["off"][:, ix],
        "rate": rate,
        "general": general,
        "byPair": by_pair,
        "language": groups(gate, f // 6),
        "leave": groups(gate, f, True),
        "tool": groups(gate, b["family"]),
        "pass": passed(rate, general),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

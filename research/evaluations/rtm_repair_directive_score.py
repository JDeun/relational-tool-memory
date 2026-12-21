"""R6498. Reconstruct held purpose keys and evaluate the isolated readers."""

import numpy as np
import rtm_repair_directive_policy as p
import rtm_repair_intent_score as old
import rtm_repair_recheck_match as match

io = p.io
PINS = p.PINS
data = p.data
DEST = data.file(6498, "score")
FREEZE = "552eaa4600624a554d0868e5deb47297da85067e"
GATES = (*p.GATES, "matchedFull")


def key(d, b):
    questions = {
        q: (i, k) for i, pair in enumerate(data.HELD) for k, q in enumerate(pair)
    }
    index = np.full((2, 48), -1)
    family = np.full(48, -1)
    for n, (row, i, j) in enumerate(
        zip(d["ticket"], d["index"], d["which"], strict=True)
    ):
        q = d["items"][72 + j]
        f, k = questions[q]
        if index[k, i] != -1 or family[i] not in (-1, f):
            raise ValueError("Unmatched pair")
        restored = data.old.previous.prior_data.replace(row, q, data.old.ASK)
        np.testing.assert_array_equal(restored, b["current"][i])
        index[k, i] = n
        family[i] = f
    np.testing.assert_array_equal(np.sort(index.ravel()), np.arange(96))
    np.testing.assert_array_equal(np.bincount(family), np.full(24, 2))
    return index, family


def separation(rate, other):
    return (rate[..., 2] - other[..., 2] >= 6 / 48 - 1e-12) & (
        rate[..., 1] <= other[..., 1] + 1e-12
    )


def report():
    d = io.load(data.DEST, PINS[6494])
    b = io.load(data.old.previous.DEST, PINS[6462])
    u = io.load(p.DEST, PINS[6497])
    m = io.load(match.DEST, PINS[6503])
    ix, f = key(d, b)
    decisions = np.concatenate([u["open"], m["scores"][:, None] > 0], 1)
    gate = decisions[:, :, ix]
    general = decisions[:, :, 96:].sum(-1)
    rate = old.rates(gate)
    by_pair = old.groups(gate, f)
    np.testing.assert_allclose(rate, by_pair.mean(-2), atol=1e-14, rtol=0)
    sep = separation(rate[:, 0], rate[:, GATES.index("oldFull")])
    matched = separation(rate[:, GATES.index("first")], rate[:, -1])
    return {
        "run": 6498,
        "registration": data.REG,
        "controlRegistration": match.REG,
        "freeze": FREEZE,
        "sources": [PINS[k] for k in (6462, 6494, 6497, 6503)],
        "gates": GATES,
        "metrics": old.COLUMNS,
        "layout": "Ticket rates by model and gate, as R6484. Twenty-four paired formulations are each applied to two tickets. Style order: plain, canceled, compound. Sep is primary versus original, matched is first versus equal-development full.",
    }, {
        "ix": ix,
        "family": f,
        "gate": gate,
        "off": u["off"][:, ix],
        "rate": rate,
        "general": general,
        "byPair": by_pair,
        "language": old.groups(gate, f // 12),
        "style": old.groups(gate, (f % 12) // 4),
        "leave": old.groups(gate, f, True),
        "pass": old.passed(rate, general),
        "sep": sep,
        "matched": matched,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

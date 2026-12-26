"""R6412. Cross intervention choice and interpretation of observed evidence."""

from fractions import Fraction

import numpy as np
import rtm_repair_focus_direct as direct
import rtm_repair_reweight_data as data

io = data.io
PINS = data.PINS
score = direct.score
history = direct.history
DEST = data.file(6412, "channel")
METHODS = ("discrete", "continuous")


def orient(relation, episode, attenuation):
    # Signed means combine by multiplying their likelihood ratios. Keep the
    # individual contribution separate from the relation-only estimate.
    u = episode * attenuation
    den = 1 + u * relation
    if np.any(den <= 0):
        raise ValueError("Incompatible observations")
    delta = u * (1 - relation**2) / den
    return np.stack((delta, relation), -1)


def encode(b, v, d, h, f):
    # Register only response branches reachable under either inspection policy.
    relation = v["part"][v["index"][2, 1:].T, 1].reshape(-1, 8, 2)
    episode = v["part"][v["index"][1, 0], 0]
    book = {}

    def add(pair):
        return book.setdefault(tuple(pair), len(book))

    for k in (0, 1):
        keep = v["part"][:, 1 - k] == 0
        positive = v["part"][keep, k].max()
        pair = np.array([positive, 0.0]) if not k else np.array([0.0, positive])
        add(pair)
        add(-pair)
    rows = {}
    for n in history.COUNTS:
        tables = []
        policies = []
        factors = []
        for i in range(n + 1):
            mode = h[f"action{n}"][i]
            discrete = b["policy"][-1, d["lookup"][mode]]
            advanced = f[f"mask{n}"][i]
            selection = np.stack([discrete, advanced / advanced.sum(-1, keepdims=True)])
            policies.append(selection)
            active = selection.sum(0) > 0
            attenuation = float(1 - 2 * Fraction(f[f"exact{n}"][i]))
            factors.append(attenuation)
            continuous = orient(relation, episode[:, None, None], attenuation)
            signed = continuous.sum(-1)
            sign = np.where(np.abs(signed) < 1e-14, 0, np.sign(signed))
            np.testing.assert_array_equal(sign, f[f"sign{n}"][i])
            idx = v["index"][0, 1:].T[d["lookup"][mode]].reshape(-1, 8, 2)
            table = np.full((2, *relation.shape), -1, dtype=np.int32)
            for j, part in enumerate((v["part"][idx], continuous)):
                distinct, inverse = np.unique(
                    part[active].reshape(-1, 2), axis=0, return_inverse=True
                )
                codes = np.array([add(pair) for pair in distinct])
                table[j, active] = codes[inverse].reshape(-1, 2)
            tables.append(table)
        rows[f"pick{n}"] = np.stack(policies)
        rows[f"map{n}"] = np.stack(tables)
        rows[f"factor{n}"] = np.array(factors)
    for pair in list(book):
        add(-np.asarray(pair))
    parts = np.array(list(book))
    reverse = np.array([book[tuple(-p)] for p in parts])
    np.testing.assert_array_equal(parts[reverse], -parts)
    return {"part": parts, "reverse": reverse, "pure": np.array([0, 2]), **rows}


def report():
    _, _, b, v, _, _, _ = score.inputs()
    d = io.load(direct.drift.DEST, PINS[6407])
    h = io.load(history.DEST, PINS[6408])
    f = io.load(direct.DEST, PINS[6410])
    raw = encode(b, v, d, h, f)
    return {
        "run": 6412,
        "registration": data.REG,
        "sources": [PINS[k] for k in (6380, 6383, 6407, 6408, 6410)],
        "methods": METHODS,
        "layout": "Each count maps to two inspection policies, then two evidence interpretations by context, action and observed bit. Minus one denotes unreachable actions. No ticket label. First four channel rows are positive/negative pure episode and relation.",
    }, raw


if __name__ == "__main__":
    io.save(DEST, *report())

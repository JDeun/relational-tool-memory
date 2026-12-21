"""R7279. Construct candidate policies and comparator mixtures, not deployment weights."""

import numpy as np
import rtm_repair_recommit_score as source

io, PINS = source.io, source.PINS
REG = "8b15021d29d7e35c465231c6e79368ed9a976f71"
N = 4096
SOURCES = (7160, 7270, 7273, 7276)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-twosided-{label}.json"


DEST = file(7279, "policy")


def inputs():
    data = source.s.inputs()
    options = io.load(source.p.DEST, PINS[7276])["options"]
    return *data, options


def payoff(index, state, raw, mass, options, pooled):
    if (
        index.shape != (128, 3)
        or not np.isin(index[:, 2], range(2)).all()
        or raw.shape != (13, 128, 83)
        or not np.isin(raw, [-1, 0, 1]).all()
        or options.shape != (4, 5)
        or not np.isin(options, range(13)).all()
        or state.shape != (17, 4, 2, 2, 2, 16)
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid game inputs")
    slot = index[:, :2] @ [2, 1]
    if not np.array_equal(np.sort(slot), np.repeat(np.arange(16), 8)):
        raise ValueError("Unbalanced slots")
    w = source.p.p.prev.dev.probabilities(mass).ravel()
    prob = np.stack([w @ (state.reshape(-1, 16) == k) for k in range(4)])
    votes = raw[options].astype(np.int64)
    values = (votes[..., :1] - votes[..., 1:]) * (1 - 2 * index[:, 2, None])
    values = values.transpose(0, 2, 1, 3)
    if pooled:
        values = values[:, np.argsort(slot)].reshape(4, 16, 8, 5, 82).sum(2)
    else:
        prob = prob[:, slot]
    # A tie earns one unit and a correct answer two, averaged over 128 tickets.
    return values, prob / 256


def play(values, weight):
    if (
        values.shape[:2] != weight.shape
        or values.shape[2:] != (5, 82)
        or values.dtype.kind != "i"
        or np.max(abs(values)) > 16
        or not ((weight >= 0) & (weight <= 1)).all()
        or weight.size > 512
    ):
        raise ValueError("Unbounded or inconsistent game")
    d = values.reshape(-1, 5, 82).astype(np.int64)
    # For each ticket the weight is constant across all five actions.
    # Rounding only selects the next column. Certificates use unrounded weights.
    w = np.rint(weight.ravel() * 256 * 1_000_000_000).astype(np.int64)
    ids = np.arange(len(d))
    count = np.zeros((len(d), 5), dtype=np.int32)
    mix = np.ones(82, dtype=np.int32)
    utility = d.sum(-1)
    penalty = np.zeros(82, np.int64)
    for _ in range(N):
        action = utility.argmax(1)
        count[ids, action] += 1
        penalty += w @ d[ids, action]
        choose = penalty.argmin()
        mix[choose] += 1
        utility += d[:, :, choose]
    return count.reshape(*weight.shape, 5), mix


def report():
    index, f, mass, options = inputs()
    result = {}
    for pooled, name in ((True, "slot"), (False, "query")):
        rows = [
            play(*payoff(index, f["state"], raw, mass, options, pooled))
            for raw in f["raw"]
        ]
        result[name] = np.stack([r[0] for r in rows])
        result[name + "Mix"] = np.stack([r[1] for r in rows])
    return {
        "run": 7279,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "updates": N,
        "layout": "Oracle action counts by model and final orientation, slot or ticket, and action. Direct counts start at one per comparator. Filled with development labels to bound the best possible advantage.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())

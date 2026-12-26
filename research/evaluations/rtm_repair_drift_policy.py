"""R6539. Freeze chronological decisions under identical checked evidence."""

import numpy as np
import rtm_repair_drift_trust as trust

io = trust.io
PINS = trust.PINS
data = trust.data
stream = trust.stream
prior = trust.route.prior
DIRECT = ("noFocus", "linear", "tanh", *prior.HEADS[6:26], *trust.route.GATES)
HEADS = ("internal", "off", *DIRECT, *prior.HEADS[26:])
EXT = slice(2, 2 + len(DIRECT))
MATCH = slice(EXT.stop, len(HEADS))
DEST = data.file(6539, "policy")


def levels(x):
    return np.concatenate(
        [(1 + np.sign(x)) * 0.5, 1 / (1 + np.exp(-x.clip(-60, 60)))], axis=0
    )


def decisions(u, text, gate, q, ticket, xy):
    if not np.isfinite(xy).all():
        raise ValueError("Invalid observed evidence")
    shape = xy.shape[:-1]
    rows = np.broadcast_to(ticket, shape).reshape(-1)
    x, y = xy.reshape(-1, 2).T
    estimates = trust.route.probabilities(gate, text[8])
    np.testing.assert_array_equal(q, estimates[trust.route.GATES.index("routeHalf")])
    a = np.concatenate([levels(text), estimates])
    out = []
    for seed in range(2):
        fixed = levels(u["pure"][seed].T)

        def mix(r):
            return r[:, rows] * x - (1 - r[:, rows]) * y

        raw = np.stack([u["margin"][seed].ravel(), u["base"][rows], 0.5 * (x - y)])
        h = np.concatenate(
            [raw, u["external"][seed].reshape(2, -1), mix(a), mix(fixed)]
        )
        if not np.isfinite(h).all() or len(h) != len(HEADS):
            raise ValueError("Invalid reader")
        out.append(np.sign(h).astype(np.int8).reshape(len(h), *shape))
    ans = np.stack(out).swapaxes(1, 2)
    expected = np.sign(q[rows] * x - (1 - q[rows]) * y).reshape(shape)
    np.testing.assert_array_equal(
        ans[:, :, HEADS.index("routeHalf")], np.stack([expected, expected])
    )
    return ans


def report():
    z = io.load(trust.DEST, PINS[6536])
    a = io.load(data.DEST, PINS[6532])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    prev = io.load(prior.DEST, PINS[6451])
    parts = v["part"][z["observed"]]
    choice = []
    for j, name in enumerate(trust.MODELS):
        u = io.load(data.file(6537 + j, "apply-" + name), PINS[6537 + j])
        ref = io.load(data.prior_data.file(6431 + j, "apply-" + name), PINS[6431 + j])
        text = prior.readers(u, ref, a["family"], prev["coef"][j])
        xy = (parts[None] * z["weight"][j, ..., None]).sum(-1)
        choice.append(decisions(u, text, z["gate"][j], z["q"][j], z["ticket"], xy))
    return {
        "run": 6539,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6412, 6431, 6432, 6451, 6532, 6536, 6537, 6538)],
        "models": trust.MODELS,
        "rules": trust.RULES,
        "heads": HEADS,
        "scenarios": stream.SCENARIOS,
        "layout": "Signs by model, seed, trust rule, reader, scenario, population, independent path, time. No outcome or unobserved damage is used to select an action.",
    }, {"choice": np.stack(choice)}


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6340. Independent enumeration over the four actual paired states per request."""

import numpy as np
import rtm_repair_follow_score as score

io = score.io
PINS = score.PINS
data = score.data
ex = score.ex
priority = score.priority
DEST = data.file(6340, "verify")
REG = "b80a1cfeb231d27fd718c8a5dd7b853c04a1b139"
SEED = 632805
COMPARE = (
    "joint/uniform",
    "joint/own-fixed",
    "joint/own-switch",
    "joint/subtract-switch",
    "subtract/subtract-switch",
    "joint/linear",
    "joint/tanh",
)
STATES = np.indices((4, 4, 4, 4)).reshape(4, -1).T


def enumerate_group(selected, other, joint):
    cells = np.stack(
        [
            1 - selected - other + joint,
            other - joint,
            selected - joint,
            np.full_like(other, joint),
        ],
        -1,
    )
    if cells.min() < -1e-12:
        raise ValueError("Invalid probability")
    weight = cells[:, np.arange(4), STATES].clip(min=0).prod(-1)
    np.testing.assert_allclose(weight.sum(-1), 1, rtol=0, atol=1e-12)
    missed = STATES % 2
    start = weight @ (1 - missed.sum(-1) / 4)

    def evaluate(raw):
        values = np.broadcast_to(raw, (*selected.shape, 2))[
            :, np.arange(4), STATES // 2
        ]
        tied = values == values.max(-1, keepdims=True)
        saved = (missed * tied).sum(-1) / tied.sum(-1)
        return start + (weight * saved).sum(-1) / 4

    return evaluate


def bootstrap(values):
    # Resample the same request groups for all models, seeds and environments.
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(256, np.full(256, 1 / 256), size=4096) / 256
    return np.quantile(values @ w.T, [0.025, 0.975], axis=-1)


def report():
    p = io.load(priority.DEST, PINS[6337])
    v = io.load(score.DEST, PINS[6339])
    z = io.load(ex.DEST, PINS[6334])
    a = io.load(data.DEST, PINS[6328])
    obs = io.load(ex.dev.DEST, PINS[6311])["law"].sum(0)
    r, c, h, _ = z["testRows"].transpose(2, 0, 1)
    episode = obs[h, 1] / obs[h].sum(-1)
    t = v["topic"][r]
    zero = np.where(a["cases"][c, 0] == t, episode, 0.0) + np.where(
        a["cases"][c, 1] == t, 1 - episode, 0.0
    )
    np.testing.assert_allclose(zero, v["risk"], atol=1e-12, rtol=0)
    check = np.full_like(v["scores"], np.nan)
    for i, j, e in np.ndindex(2, 2, 4):
        high, low, joint = v["rates"][e]
        for k, choice in enumerate(p["choice"][i, j]):
            sel = np.where(choice == 0, zero, 1 - zero)
            chance = high * sel + low * (1 - sel)
            exact = enumerate_group(chance, low + high - chance, joint)
            result = [exact(0), exact(p["frequency"][e, :, None])]
            for idx in range(4):
                default = exact(p["low"][i, j, k, idx])
                alt = exact(p["high"][i, j, k, idx])
                switch = p["switch"][e]
                result.extend([default, (1 - switch) * default + switch * alt])
            check[i, j, k * 10 : k * 10 + 10, e] = result
            if k == 0:
                for idx in range(3):
                    check[i, j, -3 + idx, e] = exact(p["learned"][i, j, idx, e])
    if not np.isfinite(check).all():
        raise ArithmeticError("Uncomputed comparator")
    np.testing.assert_allclose(check, v["scores"], rtol=0, atol=1e-10)
    arr = check.mean((1, 3))
    delta = arr[:, score.PRIMARY, None] - arr[:, [score.ARMS.index(k) for k in COMPARE]]
    return {
        "run": 6340,
        "registration": REG,
        "sources": [PINS[n] for n in (6311, 6328, 6334, 6337, 6339)],
        "seed": SEED,
        "draws": 4096,
        "compare": COMPARE,
        "layout": "Joint internal minus each named method. Paired bootstrap intervals condition on the given tool inventory, models and rates. Errors are maximum absolute discrepancies across all groups.",
    }, {
        "maxError": abs(check - v["scores"]).max(-1),
        "mean": delta.mean(-1),
        "interval": bootstrap(delta),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

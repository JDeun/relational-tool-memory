"""R6397. Paired training with a posterior target and reversed channel signs."""

import numpy as np
import rtm_repair_focus_data as data
import rtm_repair_transfer_channel as channel

io = data.io
PINS = data.PINS
DEST = data.file(6397, "train")
SEEDS = (639401, 639402)


def sample(seed, a, c, z, b, v):
    rng = np.random.default_rng(seed)
    mass = z["weight"].sum(1)
    context = rng.choice(len(mass), size=2048, p=mass / mass.sum())
    actions = np.array([rng.choice(8, p=b["policy"][-1, i]) for i in context])
    prob = (z["weight"][context] * c["answers"][actions]).sum(1) / mass[context]
    reply = (rng.random(len(context)) < prob).astype(int)
    index = v["index"][0, 1 + 2 * actions + reply, context]
    parts = v["part"][index]
    x = np.stack([parts, -parts], 1).reshape(-1, 2)
    lookup = {tuple(p): j for j, p in enumerate(v["part"])}
    ids = np.array([lookup[tuple(pair)] for pair in x])
    rows = rng.integers(96, size=len(context)).repeat(2)
    target = (1 + (1 - 2 * a["train"][rows]) * x.sum(-1)) / 2
    np.testing.assert_allclose(target[::2] + target[1::2], 1, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(v["part"][ids], x)
    return {
        "receipt": np.column_stack((context, actions, reply)),
        "row": rows,
        "partIndex": ids,
        "target": target,
    }


def report():
    a = io.load(data.DEST, PINS[6394])
    c = io.load(channel.support.DEST, PINS[6376])
    z = io.load(channel.balance.mixed.DEST, PINS[6378])
    b = io.load(channel.balance.DEST, PINS[6380])
    v = io.load(channel.DEST, PINS[6383])
    rows = [sample(seed, a, c, z, b, v) for seed in SEEDS]
    return {
        "run": 6397,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6376, 6378, 6380, 6383, 6394)],
        "seeds": SEEDS,
        "layout": "Training draws by seed. Receipt is context, chosen inspection and response. A development ticket is read with that channel pair then its opposite, with complementary soft labels for choosing operation zero.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())

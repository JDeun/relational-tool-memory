"""R6434. Compare the same tickets after an instruction intervention."""

import numpy as np
import rtm_repair_priority_policy as policy
import rtm_repair_reweight_opposite as opposite
from rtm_repair_focus_audit import hit, resolved

score = opposite.score
data = policy.data
io = data.io
PINS = data.PINS
DEST = data.file(6434, "score")
FREEZE = "79b9aff438582f830c8a5bfcf04f8442a36a4171"
METHODS = ("original", *policy.METHODS)


def keys(a, b):
    for k in ("family", "past", "ordinary"):
        np.testing.assert_array_equal(a[k], b[k])
    dev = data.prior.base.dev
    for k, old, new in (
        ("current", dev.ASK, data.EARLY),
        ("defer", dev.SKIP, data.LATE),
    ):
        np.testing.assert_array_equal(data.replace(b[k], new, old), a[k])
    return score.key(a)


def signed(z, q, d, v):
    cell = score.branch_mass(z, q["reply"][0], z["weight"] / z["weight"].sum())
    rows = []
    for w in (cell, cell[d["switch"]]):
        dist = score.table(v, 32, w)[:, 1, 1]
        rows.append(dist[..., 0] - dist[..., 1])
    return rows


def rates(corr, ends, grid):
    stable, flipped = ends
    mass = np.stack(
        [resolved(hit(r), 32) @ ((1 - r) * stable + r * flipped) for r in grid]
    )
    return 0.61375 + 0.21375 * np.einsum("msdhu,ru->msdhr", corr, mass, optimize=True)


def report():
    c, z, q, old, d, v, a, p = score.inputs()
    np.testing.assert_array_equal(c["answers"], q["reply"][0])
    np.testing.assert_allclose(
        old["point"],
        np.broadcast_to(0.4 + 0.4275 * np.eye(2), (6, 2, 2)),
        rtol=0,
        atol=1e-15,
    )
    raw = io.load(score.DEST, PINS[6419])
    split = io.load(opposite.cluster.split.DEST, PINS[6422])
    prev = io.load(opposite.DEST, PINS[6425])
    topic, pairs, language = keys(a, io.load(data.DEST, PINS[6428]))
    for k, x in zip(
        ("topic", "pairs", "language"), (topic, pairs, language), strict=True
    ):
        np.testing.assert_array_equal(x, raw[k])
    new = io.load(policy.DEST, PINS[6433])
    choices = np.concatenate([p["choice"][:, :, None, :11], new["choice"]], axis=2)
    corr = np.einsum("msdhtu,t->msdhu", choices, 1.0 - 2 * topic) / len(topic)
    ends = signed(z, q, d, v)
    base, shift = [rates(corr, ends, ref["grid"]) for ref in (raw, split)]
    for x, ref in ((base, raw), (shift, split)):
        np.testing.assert_allclose(
            x[:, :, 0], ref["rate"][:, :, :11, 1, :, 1, 1], atol=1e-12, rtol=0
        )
    avg = np.stack([base.mean(-1), shift.mean(-1)], 2)
    upper, same, pair, lost, wrong = opposite.decompose(choices, pairs, prev["mass"])
    np.testing.assert_allclose(pair.mean(-1), avg[:, :, 0], atol=1e-12, rtol=0)
    return {
        "run": 6434,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [
            PINS[n]
            for n in (
                6376,
                6378,
                6401,
                6402,
                6407,
                6412,
                6413,
                6418,
                6419,
                6422,
                6425,
                6428,
                6433,
            )
        ],
        "methods": METHODS,
        "heads": policy.HEADS,
        "layout": "Score by model, seed, method, reader, drift. Avg puts grid before method. Pair outcomes and regret use the original nine-point mixture and replace drift by pair.",
    }, {
        "topic": topic,
        "pairs": pairs,
        "language": language,
        "base": base,
        "shift": shift,
        "avg": avg,
        "upper": np.array(upper),
        "same": same,
        "pair": pair,
        "lost": lost,
        "wrong": wrong,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6419. Score all four cells of the inspection by memory interpretation test."""

from math import comb

import numpy as np
import rtm_repair_reweight_policy as policy

channel = policy.channel
direct = channel.direct
history = channel.history
prior = channel.score
data = channel.data
PINS = data.PINS
io = data.io
DEST = data.file(6419, "score")
FREEZE = "b1f495ea6993a7212588e67ef2f9afe50b048b5b"
GRID = direct.drift.GRID


def inputs():
    return tuple(
        io.load(path, PINS[n])
        for path, n in (
            (prior.channel.support.DEST, 6376),
            (prior.channel.balance.mixed.DEST, 6378),
            (prior.probe.DEST, 6401),
            (prior.DEST, 6402),
            (direct.drift.DEST, 6407),
            (channel.DEST, 6412),
            (data.DEST, 6413),
            (policy.DEST, 6418),
        )
    )


def key(a):
    table = {
        data.base.notice.prompts(f, t, data.base.tools)[0]: (f, k, j)
        for f, pairs in enumerate(data.language.PAIRS)
        for k, pair in enumerate(pairs)
        for j, t in enumerate(pair)
    }
    if len(table) != 48 or set(a["current"][:, 0]) != set(table):
        raise ValueError("Ticket mismatch")
    fam, k, topic = np.array([table[t] for t in a["current"][:, 0]]).T
    np.testing.assert_array_equal(fam, a["family"])
    return topic, np.argsort(8 * fam + 2 * k + topic).reshape(24, 2), k % 2


def branch_mass(z, reply, w):
    allowed = (reply[:, :, None] == np.arange(2)).reshape(len(reply), -1, 2)
    return np.stack(
        [
            np.einsum("rh,ahb->rab", w * (z["target"] == label), allowed, optimize=True)
            for label in (0, 1)
        ],
        axis=-1,
    )


def table(v, n, cell):
    bits = v[f"map{n}"]
    pick = v[f"pick{n}"]
    out = np.zeros((n + 1, 2, 2, len(v["part"]), 2))
    for j, action in np.ndindex(n + 1, 2):
        choose = pick[j, action]
        use = choose > 0
        paid = choose[use, None, None] * cell[use]
        for decoder in (0, 1):
            ids = bits[j, decoder][use].ravel()
            if (ids < 0).any():
                raise ValueError("Missing branch")
            for sign in (0, 1):
                out[j, action, decoder, :, sign] = np.bincount(
                    ids, paid[..., sign].ravel(), minlength=len(v["part"])
                )
    np.testing.assert_allclose(out.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return out


def endpoints(z, q, d, v, cost, n):
    np.testing.assert_array_equal(
        q["reply"], np.broadcast_to(q["reply"][0], q["reply"].shape)
    )
    out = []
    for w in (z["weight"], z["weight"][d["switch"]]):
        cell = branch_mass(z, q["reply"][0], w / w.sum())
        dist = table(v, n, cell)
        out.append(np.einsum("mshul,jadul->mshjad", cost, dist, optimize=True))
    return np.stack(out, axis=3)


def integrate(ends, n, grid):
    # Interpolate the *population* for each preset decision. The resolved
    # count likelihood uses the evaluation grid, never a refitted posterior.
    q = history.hits(grid)
    likelihood = np.stack(
        [comb(n, k) * q**k * (1 - q) ** (n - k) for k in range(n + 1)], axis=1
    )
    w = np.stack([likelihood * (1 - grid[:, None]), likelihood * grid[:, None]], axis=1)
    return np.einsum("mshbjac,rbj->mshrac", ends, w, optimize=True)


def gates(rate):
    # Models, seeds, readers, history size, true drift, inspection, interpretation.
    primary = rate[:, :, 0]
    old = primary[..., 0, 0]
    changes = np.stack([primary[..., 0, 1] - old, primary[..., 1, 1] - old], -1)
    change_checks = np.stack(
        [changes.mean(-2) >= 0.001 - 1e-12, changes.min(-2) >= -0.005 - 1e-12], -1
    )
    avg = rate[..., 1, 1].mean(-1)
    margin = np.stack(
        [
            avg[:, :, 0] - avg[:, :, 1],
            avg[:, :, 0] - avg[:, :, policy.EXT].max(2),
            avg[:, :, 0] - avg[:, :, policy.MATCH].max(2),
        ],
        -1,
    )
    return {
        "delta": changes,
        "changeChecks": change_checks,
        "margin": margin,
        "checks": margin >= np.array([0.03, 0.01, 0.01]) - 1e-12,
    }


def report():
    c, z, q, old, d, v, a, p = inputs()
    np.testing.assert_array_equal(c["answers"], q["reply"][0])
    topic, pairs, language = key(a)
    cost = prior.choices_costs(a["family"], p["choice"], topic, old["point"])
    rows = {}
    rates = []
    for n in history.COUNTS:
        ends = endpoints(z, q, d, v, cost, n)
        rows[f"ends{n}"] = ends
        rates.append(integrate(ends, n, GRID))
    rate = np.stack(rates, 3)
    np.testing.assert_allclose(rate[:, :, 1], 0.61375, atol=1e-12, rtol=0)
    return {
        "run": 6419,
        "registration": data.REG,
        "freeze": FREEZE,
        "sources": [PINS[n] for n in (6376, 6378, 6401, 6402, 6407, 6412, 6413, 6418)],
        "heads": policy.HEADS,
        "methods": channel.METHODS,
        "history": history.COUNTS,
        "layout": "Both outputs correct by model, seed, reader, history size, true drift, inspection, evidence interpretation. Endpoint tables replace history and drift by population 0/1 and realized count. Delta contrasts evidence-only or both changes against discrete/discrete.",
    }, {
        "topic": topic,
        "pairs": pairs,
        "language": language,
        "grid": GRID,
        "rate": rate,
        **rows,
        **gates(rate),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

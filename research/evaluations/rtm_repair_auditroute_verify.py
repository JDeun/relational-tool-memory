"""R7422. Replay the full path by looking up each raw key and both API signs."""

import numpy as np
import rtm_repair_auditroute_score as s
from rtm_repair_reproduce import compare

io, p, PINS = s.io, s.p, s.PINS
DEST = p.file(7422, "verify")


def independent(d, f, t, z, history):
    # Reorder the downstream questions by ticket and never consult the saved links.
    rows = t["route"][64::2]
    ix = np.argsort(rows[:, 4])
    np.testing.assert_array_equal(rows[ix, 4], np.arange(128))
    votes = z["votes"][:, ix]
    orientation = (1 - 2 * rows[ix, 2])[:, None]
    groups = np.zeros((2, 6, 2, 8, 3, 6))
    keys = np.zeros((2, 6, 2, 8, 3))
    for m, op, e, world, past, obs, read in np.ndindex(2, 8, 2, 2, 2, 2, 2):
        j = np.flatnonzero(d["index"][:, 0] == op)
        ph, pq = ((0.95, 0.65), (0.65, 0.95))[e]
        weight = (
            (ph if world == past else 1 - ph) * (pq if world == obs else 1 - pq) / 2
        )
        weights = weight * (history[:, e] if read == 0 else (1 - history[:, e]))
        options = np.column_stack(
            [
                f["inside"][m, j, past, obs, read],
                f["off"][m, j],
                f["direct"][j, past, obs, read],
            ]
        )
        label = d["truth"][world, j, None]
        key_score = (options == label).mean(0)
        keys[m, :, e, op] += weights[:, None] * key_score
        for k in range(3):
            path = (options[:, k] < 0).astype(int)
            a = votes[m, j, :, path, :]
            target = (label * orientation[j])[:, None, :]
            score = np.where(a == target, 1.0, np.where(a == 0, 0.5, 0.0)).mean((0, 1))
            groups[m, :, e, op, k] += weights[:, None] * score
    return groups, keys


def gates(x, passed):
    y = x.mean(2)
    a = y[:, 0, :, 0, 0]
    dif = [a - y[:, j, :, 0, 0] for j in range(1, 6)]
    dif.extend(a - y[:, 0, :, r, m] for r, m in ((1, 0), (2, 0), (2, 3), (2, 4)))
    g = np.stack(dif, 2)
    low = np.stack([np.delete(g, i, 1).mean(1) for i in range(8)]).min(0)
    mean = g.mean(1)
    v = (mean >= [0.01 - 1e-12] * 5 + [0.05 - 1e-12] + [0.01 - 1e-12] * 3) & (
        low > 1e-12
    )
    return {
        "gaps": mean,
        "minimum": low,
        "linked": v[:, :6].all(1) & passed,
        "internal": v.all(1) & passed,
    }


def report():
    d, f, t, z, _ = p.inputs()
    keep = io.load(p.checks.file(7418, "score"), PINS[7418])["history"]
    h = np.stack([*keep[2, :, 0, :, 0], np.zeros(2), np.ones(2), keep[2, 0, -1, :, 0]])
    np.testing.assert_allclose(h, s.inputs()[0]["history"], rtol=0, atol=1e-12)
    x, k = independent(d, f, t, z, h)
    y = {
        "groups": x,
        "numbers": k,
        "neutral": np.full(2, 0.5),
        **gates(x, f["passed"] & z["passed"]),
    }
    compare(io.load(s.DEST, PINS[7421]), y)
    previous = io.load(p.checks.file(7418, "score"), PINS[7418])
    np.testing.assert_allclose(
        x[..., 2, :].mean((2, 3)).transpose(1, 0, 2),
        previous["api"],
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(x[..., 1, :], 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose(k[..., 1], 0.5, rtol=0, atol=1e-12)
    return {
        "run": 7422,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7418, 7420, 7421)],
        "layout": "Reorder by ticket and average raw votes over histories and probe outcomes. Check direct-key replay and disabled condition.",
    }, {q: y[q] for q in ("gaps", "minimum", "linked", "internal")}


if __name__ == "__main__":
    io.save(DEST, *report())

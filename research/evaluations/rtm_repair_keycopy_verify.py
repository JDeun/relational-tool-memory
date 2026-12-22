"""R7404. Audit inputs, state changes, ridge votes, key direction and gates."""

import numpy as np
import rtm_repair_keycopy_score as s
from rtm_repair_keycopy_check import physical
from rtm_repair_keyuse_counts import clean, verify_votes
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7404, "verify")


def audit_votes(route, r, j, v):
    y = r["logits"].astype(float)
    verify_votes(route, y[:23], r["hidden"], j, v[..., :5])
    u = y[..., 0] - y[..., 1]
    diff = u[:, ::2] - u[:, 1::2]

    def vote(x):
        return np.where(np.abs(x) > 1e-12, np.sign(x), 0)

    np.testing.assert_array_equal(v[..., 5], vote(diff[23:25]).T)
    for col, index in enumerate((1, 3 + 2 * int(j), 23), 6):
        np.testing.assert_array_equal(v[:, 0, col], vote(diff[index] - diff[index + 1]))
        np.testing.assert_array_equal(v[:, 1, col], -v[:, 0, col])
    return vote(diff[3:21]).reshape(9, 2, 160).transpose(0, 2, 1)


def independently(route, z, risk):
    g = np.stack(
        [
            np.concatenate(
                (clean(route, v[..., :5]), clean(route, v[..., 4:])[..., 1:]), -1
            )
            for v in z["votes"]
        ]
    )
    variants = np.stack(
        [
            np.stack(
                [
                    clean(route, np.repeat(v[..., None], 5, axis=-1))[..., 0].mean(0)
                    for v in arr
                ]
            )
            for arr in z["variants"]
        ]
    )
    a, b, e = p.guard.environments().T
    fixed = a + (1 - a - b) * (1 - e)
    guarded = fixed + risk * (1 - e - fixed)
    factor = (2 * np.stack((fixed, guarded), 1) - 1)[None, :, :, None, None]
    end = 0.5 + factor * (g.mean(1) - 0.5)[:, None, None]
    delta = np.stack([g[..., 3] - g[..., i] for i in (0, 5, 1, 2)], -1)
    mean = delta.mean(2).mean(1)
    lang = delta.mean(1)
    kept = np.stack([np.delete(delta, i, axis=1).mean((1, 2)) for i in range(32)])
    good = (
        (mean >= np.array([0.05, 0.05, 0.01, 0.01]) - 1e-12)
        & (kept.min(0) > 1e-12)
        & z["passed"][:, None]
    )
    used = good[:, :2].all(1) & (lang[..., :2] > 1e-12).all((1, 2))
    return {
        "clean": g,
        "all": variants,
        "end": end,
        "gaps": mean,
        "languages": lang,
        "used": used,
        "internal": used & good[:, 2:].all(1),
    }


def report():
    d, raw, _ = p.inputs()
    route, _, z = s.inputs()
    checks = np.stack([physical(r) for r in raw])
    np.testing.assert_array_equal(checks, z["checks"])
    np.testing.assert_array_equal((checks <= 1e-5).all(1), z["passed"])
    for j, r in enumerate(raw):
        votes = audit_votes(route, r, z["selected"][j], z["votes"][j])
        np.testing.assert_array_equal(votes, z["variants"][j])
    previous = io.load(p.guard.file(7385, "score"), PINS[7385])
    y = independently(route, z, previous["risk"][:, 1])
    compare(io.load(s.DEST, PINS[7403]), y)
    flips = (z["votes"][:, 32:, 0] != z["votes"][:, 32:, 1]).sum(1)
    if not np.array_equal(d["language"], route[:, 1]):
        raise ValueError("Mismatched language")
    return {
        "run": 7404,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7385, 7402, 7403)],
        "layout": "Validate all token IDs, copy scales and displacement error, restored logits, held-out decisions, SVD and symmetric channel calculation.",
    }, {"checks": checks, "flips": flips, "used": y["used"], "internal": y["internal"]}


if __name__ == "__main__":
    io.save(DEST, *report())

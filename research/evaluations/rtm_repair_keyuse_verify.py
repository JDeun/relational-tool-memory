"""R7395. Independent ridge, display changes, restoration and noisy-key law."""

import numpy as np
import rtm_repair_keyuse_score as s
from rtm_repair_keyuse_counts import clean, verify_votes
from rtm_repair_reproduce import compare

p, io, PINS, src = s.p, s.io, s.PINS, s.src
DEST = src.file(7395, "verify")


def replay(route, z, risk):
    g = np.stack([clean(route, v) for v in z["votes"]])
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
    # The binary channel is symmetric. A wrong key reverses the target effect.
    reliability = 2 * np.column_stack((fixed, guarded)) - 1
    end = 0.5 + reliability[None, :, :, None, None] * (g.mean(1) - 0.5)[:, None, None]
    d = np.stack([g[..., 3] - g[..., i] for i in range(3)], -1)
    average = d.mean(2).mean(1)
    languages = d.mean(1)
    hold = np.stack([np.delete(d, i, axis=1).mean((1, 2)) for i in range(32)])
    ok = (hold.min(0) > 1e-12) & z["passed"][:, None]
    used = (
        ok[:, 0] & (languages[..., 0].min(1) > 1e-12) & (average[:, 0] >= 0.05 - 1e-12)
    )
    return {
        "clean": g,
        "all": variants,
        "end": end,
        "gaps": average,
        "languages": languages,
        "used": used,
        "internal": used & (ok[:, 1:] & (average[:, 1:] >= 0.01 - 1e-12)).all(1),
    }


def verify(route, x, z, j):
    v = z["votes"][j]
    verify_votes(route, x["logits"], x["hidden"], z["selected"][j], v)
    cal = x["cal"]
    if cal.shape[:3] != (3, 3, 64) or cal.shape[-1] != x["hidden"].shape[-1]:
        raise ValueError("Missing calibration")
    for k in range(2):
        delta = cal[k + 1].astype(float).mean(1) - cal[0].astype(float).mean(1)
        np.testing.assert_allclose(x["vectors"][k], delta, atol=1e-7, rtol=1e-6)
    if (
        x["loc"].shape != (320,)
        or np.any(x["loc"] >= x["tokens"] - 1)
        or (x["loc"] <= 0).any()
    ):
        raise ValueError("Unexpected key position")
    if len(set(x["tags"])) != 3 or x["levels"][0] != 1:
        raise ValueError("Missing key or block")
    if x["ordinaryError"].shape != (24,):
        raise ValueError("Missing generic questions")
    logits = x["logits"].astype(float)
    m = logits[..., 0] - logits[..., 1]
    margin = m[:, 0::2] - m[:, 1::2]
    choices = np.where(abs(margin) > 1e-12, np.sign(margin), 0)
    np.testing.assert_array_equal(
        z["variants"][j], choices[3:21].reshape(9, 2, 160).transpose(0, 2, 1)
    )
    diffs = abs(logits[[21, 22]] - logits[[18, 17]]).max((1, 2))
    flips = (choices[[21, 22]] != choices[[18, 17]]).sum(1)
    drift = np.array(
        [
            *diffs,
            *flips,
            x["ordinaryError"].max(),
            (x["ordinaryFirst"] != x["ordinaryLast"]).sum(),
        ]
    )
    np.testing.assert_array_equal(drift, z["checks"][j])
    if z["passed"][j] != bool((drift <= 1e-5).all()):
        raise ValueError("Wrong restoration gate")
    return np.array([np.count_nonzero(v[32:, 0, i] != v[32:, 1, i]) for i in range(5)])


def report():
    d, raw, _ = p.inputs()
    route, _, z = s.inputs()
    y = io.load(p.guard.file(7386, "verify"), PINS[7386])
    old = io.load(p.guard.file(7385, "score"), PINS[7385])
    if not np.isclose(old["bound"].mean(), y["limits"][1]):
        raise ValueError("Incorrect branch weights")
    flips = np.stack([verify(route, x, z, j) for j, x in enumerate(raw)])
    for t in d["route"][64::2, 4]:
        if not np.array_equal(
            z["cross"][t, :, :, 1], np.tile(1 - 2 * d["key"][:, t], (4, 1))
        ):
            raise ValueError("Observation does not match rule")
    computed = replay(route, z, old["risk"][:, 1])
    compare(io.load(s.DEST, PINS[7394]), computed)
    return {
        "run": 7395,
        "registration": p.REG,
        "sources": [PINS[n] for n in (*p.SOURCES, 7385, 7386, 7393, 7394)],
        "layout": "Rebuilt held-out block selection, readout by SVD, key restoration, number reversals and symmetric reliability law.",
    }, {
        "flips": flips,
        "checks": z["checks"],
        "used": computed["used"],
        "internal": computed["internal"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

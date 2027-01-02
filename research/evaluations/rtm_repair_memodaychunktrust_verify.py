"""R9448. Audit compact construction and paired cost ratios against R9426-27."""

import numpy as np
import rtm_repair_memodaychunktrust_qwen as m
import rtm_repair_memodaypolyhistory_qwen as prior
from rtm_repair_memodaypolyhistory_audit import expectations

eq = np.testing.assert_array_equal


def close(x, y):
    np.testing.assert_allclose(x, y, rtol=0, atol=1e-9)


def check(r, ref, s, p, freq):
    eq(r["p"], p)
    eq(r["p"], ref["p"])
    rng = np.random.default_rng(944501)
    eq(r["order"], np.array([rng.permutation(24) for _ in range(24)]))
    eq(r["ns"].shape, (24, 3, 8, 9, 3))
    eq(r["errors"].shape, (3, 9, 8))
    eq(r["restoration"].shape, (3, 4, 8))
    assert r["ns"].min() > 0 and r["errors"].min() >= 0 and r["restoration"].min() >= 0
    for a, old in enumerate((1, 1, 1, 1, 2, 3, 3, 3)):
        baseline = 0 if a < 4 else min(a, 5)
        scores = r["scores"][:, a]
        same = ref["scores"][:, old]
        eq(r["storage"][:, :, a], ref["storage"][:, :, old])
        eq(s["storage"][:, a], ref["storage"][0, :, old])
        diff = max(
            abs(scores - same).max(), abs(scores - r["scores"][:, baseline]).max()
        )
        errors = r["errors"][..., a].max()
        flips = np.count_nonzero((scores > 0) != (same > 0))
        eq(s["switched"][a], flips)
        close(s["state"][a], errors)
        close(s["error"][a], diff)
        restored = not r["restoration"][..., a].any() and all(
            np.array_equal(scores[:, 0], scores[:, j]) for j in range(2, 9, 2)
        )
        valid = restored and diff <= 1e-4 and flips == 0 and errors <= 1e-3
        eq([s["restored"][a], s["valid"][a]], [restored, valid])
        for k in range(3):
            ns = r["ns"][:, k, a]
            calls = ns[:, :, 0].sum(1)
            initial = ns[:, 0, 0].mean()
            close(
                s["ms"][k, a],
                np.asarray(
                    [
                        calls.mean(),
                        np.percentile(calls, 95),
                        ns[:, :, 1].sum(1).mean(),
                        initial,
                        calls.mean() - initial,
                    ]
                )
                / 1e6,
            )
            compare = r["ns"][:, k, baseline]
            denom = compare[:, :, 0].sum(1)
            hi = ns[:, :, 2].max()
            eq(s["peak"][k, a], hi)
            close(s["fraction"][k, a], hi / compare[:, :, 2].max())
            close(s["time"][k, a], calls.sum() / denom.sum())
            draws = (freq @ calls) / (freq @ denom)
            close(s["interval"][k, a], np.percentile(draws, [2.5, 97.5]))
        accept = (
            valid
            and max(s["time"][2, a], s["interval"][2, a, 1]) <= 1.10
            and s["fraction"][2, a] <= 0.70
        )
        eq(s["allowed"][a], accept)
    eq(s["primary"], s["allowed"][2])


def report():
    draws = np.random.default_rng(944701).integers(24, size=(4096, 24))
    freq = np.stack([np.bincount(row, minlength=24) for row in draws])
    p, _ = expectations()
    s = m.read(9447)
    for i in range(2):
        check(
            m.read(9445 + i),
            prior.read(9426 + i),
            {k: v[i] for k, v in s.items()},
            p,
            freq,
        )
    return {
        "run": 9448,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9329, 9386, 9426, 9427, 9445, 9446, 9447)],
        "layout": "Validation of every reported time, paired upper bound, storage, restoration and correspondence to per-stage decisions in the original run.",
    }, {"reproduced": np.asarray(True), "primary": s["primary"], "valid": s["valid"]}


if __name__ == "__main__":
    m.io.save(m.file(9448, "verify"), *report())

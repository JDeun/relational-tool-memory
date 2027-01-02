"""R8653. Rebuild all probe commitments, emitted dates and noisy outcomes."""

import numpy as np
import rtm_repair_memodaynoise_data as data
from rtm_repair_memodaycontext_recount import _recover
from rtm_repair_memodaynoise_math import verify_interval, verify_rates
from rtm_repair_memodayprobe_audit import _receipts


def reselect(raw):
    out = np.zeros((2, 3, 6, 512), dtype=bool)
    accept = out.copy()
    for i, j in np.ndindex(2, 3):
        x, y = raw[i, j, 0], raw[i, j, 7]
        eq = (x < 0) == (y < 0)
        for start in range(0, 512, 8):
            rows = list(range(start, start + 8))
            mixed = sorted(rows, key=lambda k: (eq[k], abs(x[k]), k))[:2]
            for arm in range(6):
                ids = (
                    sorted(rows, key=lambda k: abs((x if arm == 2 else y)[k]))[:2]
                    if arm in (2, 3)
                    else mixed
                )
                out[i, j, arm, ids] = True
                for k in ids:
                    accept[i, j, arm, k] = arm >= 2 or not eq[k]
    return out, accept


def report():
    mask, result = data.read(8651), data.read(8652)
    prior = data.prior.read(8645)
    first = prior["prediction"]
    ask, accept = reselect(prior["score"])
    np.testing.assert_array_equal(ask, mask["ask"])
    np.testing.assert_array_equal(accept, mask["accept"])
    perm = data.prior.permutation()
    _receipts(perm, ask, result)
    pairs = _recover(data.prior.read(8642), "test")
    target = pairs.T[np.tile([0, 0, 0, 1, 1, 0, 1, 1], 64)]
    np.testing.assert_array_equal(target, data.prior.read(8646)["target"])
    shuffled = target[perm]
    other = pairs.sum(axis=1) - shuffled
    for i in range(2):
        values = data.prior.read(8643 + i)["values"].argmax(-1)
        for key, day in (("clean", shuffled), ("wrong", other)):
            for arm in range(8):
                initial = first[i, :, 8 if arm % 2 else 0].copy()
                if arm < 6:
                    seed, row = np.nonzero(accept[i, :, arm])
                    new = day[row]
                    if not arm % 2:
                        new = values[seed[:, None], row[:, None], new]
                    initial[seed, row] = new
                np.testing.assert_array_equal(initial, result[key][i, :, arm])
    args = (result["clean"], result["wrong"], perm, target)
    seed_rates = verify_rates(*args)
    rate = seed_rates.mean(1)
    interval = verify_interval(*args)
    gap = rate[:, 2, :, :1] - rate[:, 2, :, 1:]
    for k, x in (
        ("rate", rate),
        ("bySeed", seed_rates),
        ("delta", gap),
        ("interval", interval),
    ):
        np.testing.assert_allclose(result[k], x, rtol=0, atol=1e-12)
    good, bad = (result[key][:, :, :6] == shuffled for key in ("clean", "wrong"))
    before = first[:, :, [0, 8, 0, 8, 0, 8]] == shuffled
    gain = (good & ~before).sum((3, 4)) - (before & ~good).sum((3, 4))
    span = good.sum((3, 4)) - bad.sum((3, 4))
    np.testing.assert_allclose(gain / span, result["bySeedThreshold"])
    np.testing.assert_allclose(gain.sum(1) / span.sum(1), result["threshold"])
    np.testing.assert_array_equal(accept.sum(3), result["accepted"])
    passed = (
        (gap[:, 0] >= 0.02)
        & (interval[:, 0, :, 0] > 0)
        & (interval[:, 1:, :, 0].min(1) > -0.02)
    )
    np.testing.assert_array_equal(passed, result["passed"])
    return {
        "run": 8653,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8642, 8643, 8644, 8645, 8646, 8651, 8652)],
        "layout": "Four independent paired outcomes, template and order counts, agreements and crossover audit.",
    }, {
        "veto": passed[:, 3],
        "own": passed[:, 1],
        "lexical": passed[:, [0, 2]].all(1),
        "initialErrorsCorrected": gain,
        "responsive": span,
    }


if __name__ == "__main__":
    data.io.save(data.file(8653, "verify"), *report())

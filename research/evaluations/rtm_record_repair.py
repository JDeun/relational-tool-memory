"""R1137. What can be gained by repairing only paired causal contrast?"""

import json

import numpy as np
import rtm_record_consensus_score as previous
import torch

b, root, gap = previous.b, previous.study.root, previous.gap


def axes(x):
    a, c = np.moveaxis(x, -2, 0)
    return (a + c) / 2, (a - c) / 2


def solve(base, one, two, y, visible):
    assert base.shape == one.shape == two.shape == y.shape
    low, high = np.minimum(one, two), np.maximum(one, two)
    assert np.all((base >= low - 1e-12) & (base <= high + 1e-12))
    a, c = np.moveaxis(low, -2, 0)
    d, e = np.moveaxis(high, -2, 0)
    m, z = axes(base)
    v, q = axes(y)
    for x in (base, one, two):
        assert np.all(abs(axes(x)[1][~visible]) < 1e-12)

    def pair(r, s):
        return np.stack((r + s, r - s), -2)

    new_z = np.clip(q, np.maximum(a - m, m - e), np.minimum(d - m, m - c))
    new_m = np.clip(v, np.maximum(a - z, c + z), np.minimum(d - z, e + z))
    common = np.clip(v, np.maximum(a, c), np.minimum(d, e))
    options = {
        "contrast": pair(m, np.where(visible, new_z, 0)),
        "mean": pair(new_m, z),
        "both": np.where(
            visible[..., None, :], np.clip(y, low, high), common[..., None, :]
        ),
    }
    np.testing.assert_allclose(axes(options["contrast"])[0], m, atol=1e-12, rtol=0)
    np.testing.assert_allclose(axes(options["mean"])[1], z, atol=1e-12, rtol=0)

    def loss(x):
        return ((x - y) ** 2).mean(-2)

    for p in options.values():
        assert np.all((p >= low - 1e-12) & (p <= high + 1e-12))
        assert np.all(abs(axes(p)[1][~visible]) < 1e-12)
        assert np.all(loss(p) <= loss(base) + 1e-12)
        assert np.all(loss(options["both"]) <= loss(p) + 1e-12)
    return options


def ci(diff, mask):
    n = mask.sum(-1)
    sums = (diff * mask).sum(-1)
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )
    size = n[indices].sum((1, 2, 3))
    assert size.min() > 0
    gain = sums[indices].sum((1, 2, 3)) / size
    return {
        "gain": float(sums.sum() / n.sum()),
        "bounds": np.quantile(gain, [0.025, 0.975]).tolist(),
        "pairs": int(n.sum()),
    }


def report():
    locked = b.fresh.read(previous.study.PATH)
    assert previous.digest(locked) == previous.test.old.LOCK
    ref = json.loads((root / "rtm-autoresearch-1136-consensus.json").read_bytes())
    assert ref["forecasts"] == previous.LOCK
    _, preds, weights, _, y, phase = previous.study.trial.controls()
    groups, visible = gap.visibility(phase)
    one, two = preds["apply"], preds["conditional"]

    def loss(x):
        return float(((x - y) ** 2).mean())

    best = min(preds, key=lambda k: loss(preds[k]))
    rows = {}
    for m, arms in locked["outputs"].items():

        def forecast(k, arms=arms):
            w = np.array(arms[k])
            assert np.all((w == 0) | (w == weights["conditional"]))
            return np.where(w > 0, two, one)

        base = forecast("internal_toward")
        direct = forecast("bilinear_filter")
        assert abs(loss(base) - ref["models"][m]["brier"]["internal_toward"]) < 1e-12
        assert abs(loss(preds[best]) - min(ref["models"][m]["brier"].values())) < 1e-12
        options = solve(base, one, two, y, visible)
        interval = ci(
            gap.split(direct - y)[1] - gap.split(base - y)[1], groups["revealed"]
        )
        check = ref["attribution"][m]["groups"]["revealed"]["gap"]["joint"]
        assert abs(interval["gain"] - check) < 1e-12
        rows[m] = {
            "base": loss(base),
            "observedContrast": interval,
            "bounds": {
                k: {
                    "brier": loss(v),
                    "gain": loss(base) - loss(v),
                    "vsBest": loss(preds[best]) - loss(v),
                    "possible": loss(preds[best]) - loss(v) >= 0.0005,
                }
                for k, v in options.items()
            },
        }
    return {
        "run": 1137,
        "heldTargets": y.size,
        "newTargets": 0,
        "best": best,
        "bestBrier": loss(preds[best]),
        "prior": previous.digest(ref),
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

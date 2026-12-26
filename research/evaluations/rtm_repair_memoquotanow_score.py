"""R8081. Paired same-stream intervention timing with unchanged observations."""

import numpy as np
import rtm_repair_memoquotaaudit_score as delayed
import rtm_repair_memoquotanow_policy as p

io, PINS = p.io, p.PINS
LOCK = "f54450634a1e55f16f06f2f4916359aeb54ccdda27725e99e3b0779ea7a2ec2a"
COMMIT = "0712523b1fcc4a1ef08a6d761598b1e3818d63c2"
DEST = p.file(8081, "score")


def contrasts(correct, by_change):
    old, now = correct.mean(axis=(2, 3))
    n = len(now)
    direct = np.broadcast_to(now[:, None, [5, 4], 2], (n, 3, 2))
    refs = np.concatenate([old[:, 5, :, None], now[:, 2, :, None], direct], axis=2)
    dif = now[:, 5, :, None] - refs
    delta = dif.mean(0)
    draw = np.random.default_rng(808002).integers(n, size=(4096, n))
    interval = np.moveaxis(
        np.quantile(dif[draw].mean(1), [0.025, 0.975], axis=0), 0, -1
    )
    recovery = by_change[1, 1, 5] - by_change[0, 1, 5]
    lo = interval[..., 0]
    passed = (
        (delta[:, 0] >= 0.01) & (lo[:, 0] > 0) & (recovery >= 0.05) & (delta[:, 1] >= 0)
    )
    internal = ((delta[:, 2:] >= 0.02) & (lo[:, 2:] > 0)).all(-1)
    return {
        "differences": dif,
        "delta": delta,
        "interval": interval,
        "recovery": recovery,
        "pass": passed[:2],
        "internal": internal[:2],
    }


def score(x, truth, d):
    later = delayed.score(x, truth, d)
    fresh = {k[4:]: v for k, v in x.items() if k.startswith("now_")}
    earlier = delayed.score({**x, **fresh}, truth, d)
    keys = (
        "correct",
        "approved",
        "accuracy",
        "approval",
        "byKind",
        "byChange",
        "usage",
    )
    out = {k: np.stack((later[k], earlier[k])) for k in keys}
    return {**out, **contrasts(out["correct"], out["byChange"])}


def report():
    if PINS[8080] != LOCK:
        raise ValueError("Changed paired decisions")
    x = io.load(p.DEST, LOCK)
    truth = p.prior.build(p.SEED)
    for k in ("public", "audit"):
        np.testing.assert_array_equal(truth.pop(k), x[k])
    d = io.load(p.base.DEST, PINS[8062])
    return {
        "run": 8081,
        "registration": p.REG,
        "sources": [PINS[8062], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "readers": p.READERS,
        "layout": "R8078 metrics stacked by timing, delayed first. Compare immediate margin to delayed margin, immediate local, immediate same-controller direct and immediate Bayesian direct. Recovery is the timing gain in blocks where direction changed. Paired resampling by stream.",
    }, {**truth, **score(x, truth, d)}


if __name__ == "__main__":
    io.save(DEST, *report())

"""R1853. One global threshold per condition versus full-information action selection."""

import json
from fractions import Fraction

import numpy as np
import rtm_trust_analog_allocate_score as prior
import torch

fit, run = prior.fit, prior.run
LOCK = "7c130b2256d4e1407ebfabc79616c5af09a97f27cb4655c8cdf4e91845609bb1"
REF = "52b4001b3d0e11cab8f44b17cafa861657466a447dee21d57f5ae61b64ab7caf"
CONTROLS = ("q_current", "direct_choose", "direct_current", "permuted_choose")


def sweep(vh, vr, h, r, w):
    assert w.min() > 0 and abs(w.sum() - 1) < 1e-12
    assert (vh >= 0).all() and (vr >= 0).all()
    x = vh - 1e-15
    history = float((w * h).sum())
    current = float((w * r).sum())
    default = float((w * np.where(x > vr, h, r)).sum())
    oracle = float((w * np.minimum(h, r)).sum())
    # Start with lambda=0. Drop all tied historical choices together. Exact
    # ratios of binary64 inputs avoid manufacturing unachievable cut points.
    updates = {}
    for a, b, g in zip(x.ravel(), vr.ravel(), (w * (r - h)).ravel(), strict=True):
        if a > 0 and b > 0:
            at = Fraction(float(a)) / Fraction(float(b))
            updates[at] = updates.get(at, 0.0) + float(g)
    initial = float((w * np.where(x > 0, h, r)).sum())
    cuts = [initial]
    for k in sorted(updates):
        cuts.append(cuts[-1] + updates[k])
    final = float((w * np.where((x > 0) & (vr == 0), h, r)).sum())
    assert abs(final - cuts[-1]) < 1e-12
    best = min(*cuts, history, current)
    assert oracle <= best + 1e-12 and best <= default + 1e-12
    return {
        "history": history,
        "current": current,
        "choose": default,
        "free": oracle,
        "threshold": best,
        "thresholdCount": len(cuts),
        "zeroReplyValue": int((vr == 0).sum()),
    }


def values(ctx, s, p, hit, y):
    mass = fit.calibrated(ctx, torch.from_numpy(s)).numpy()
    raw = mass.sum(-2).swapaxes(1, 2)
    joint = raw * np.stack([1 - p, p])[:, None, ..., None]
    rows = []
    for a in (0.9, 0.1):
        h, r, _, vh, vr = prior.plan(
            joint * np.array([a, 1 - a]).reshape(1, 2, 1, 1, 1)
        )
        history = np.where(hit, h[1], h[0])
        rows.append((vh, vr, (history - y.ravel()) ** 2, (r[0] - y.ravel()) ** 2))
    return tuple(np.stack(v) for v in zip(*rows, strict=True))


def report():
    path = fit.mem.data.root / "rtm-autoresearch-1852-allocation.json"
    sha = fit.mem.data.seal.sha
    assert sha(path) == REF and sha(run.PATH) == LOCK
    assert sha(fit.PATH) == run.LOCK and sha(fit.mem.PATH) == run.learn.exp.LOCK
    ref = json.loads(path.read_text())["panels"]["mixture"]
    rows, train = fit.mem.inputs()
    panels = {}
    with (
        np.load(run.PATH, allow_pickle=False) as f,
        np.load(fit.PATH, allow_pickle=False) as old,
        np.load(fit.mem.PATH, allow_pickle=False) as bank,
    ):
        for key, y, valid, _ in prior.phase.phases():
            s, p, hit = prior.verify(f, old, key, rows, train, bank)
            vals = values(fit.context(rows[key]), s[0], p, hit, y)
            for i, period in enumerate(("usual", "shifted")):
                name = key + "_" + period
                sel = np.repeat(valid & (np.arange(256) // 128 == i), 7)
                assert sel.sum() == 448
                freq = np.outer([0.9, 0.1], [0.5] + [0.5 / 7] * 7)
                w = np.broadcast_to(freq[..., None] / 448, (2, 8, 448))
                result = sweep(*(v[..., sel] for v in vals), w)
                scores = ref[name]["0.1"]["matched"]
                for k in ("current", "history", "choose"):
                    assert abs(result[k] - scores["internal_" + k]["brier"]) < 1e-12
                best = min(CONTROLS, key=lambda k: scores[k]["brier"])
                baseline = scores[best]["brier"]
                panels[name] = result | {
                    "control": best,
                    "baseline": baseline,
                    "gain": {
                        k: baseline - result[k] for k in ("free", "threshold", "choose")
                    },
                }
    return {
        "run": 1853,
        "development": True,
        "reference": REF,
        "source": LOCK,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

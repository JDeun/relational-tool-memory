"""R1133. Exact hindsight ceilings on binary trust with bounded score thresholds."""

import json

import numpy as np
import rtm_record_utility_internal as trial
import torch

root, b = trial.root, trial.b


def envelope(s, gain, limit=64):
    assert s.shape == gain.shape and np.isfinite(s).all() and np.isfinite(gain).all()
    unique, index = np.unique(s.ravel(), return_inverse=True)
    value = np.bincount(index, weights=gain.ravel())
    # Rows indexed by the last action, columns by number of groups processed.
    # A switch after group i changes only the gain of the suffix following i.
    prefix = np.r_[0.0, value.cumsum()]
    kept = np.zeros_like(prefix)
    weak = prefix.copy()
    best = [max(kept[-1], weak[-1])]
    for _ in range(limit):
        kept, weak = (
            np.maximum(kept, np.maximum.accumulate(weak)),
            np.maximum(weak, prefix + np.maximum.accumulate(kept - prefix)),
        )
        best.append(max(kept[-1], weak[-1]))
    out = np.array(best) / s.size
    ceiling = value.clip(min=0).sum() / s.size
    assert out[-1] <= ceiling + 1e-12 and np.min(np.diff(out)) >= -1e-12
    return len(unique), out, float(ceiling)


def compare(s, gain, target):
    s = np.asarray(s).reshape(gain.shape)
    n, curve, ceiling = envelope(s, gain)
    np.testing.assert_allclose(envelope(-s, gain)[1], curve, atol=1e-12, rtol=0)
    sign = float((gain * (s > 0)).mean())
    reverse = float((gain * (s < 0)).mean())
    assert curve[1] + 1e-12 >= max(sign, reverse)
    return {
        "unique": n,
        "sign": sign,
        "reverse": reverse,
        "gain": curve.tolist(),
        "unlimited": ceiling,
        "firstAtTarget": next((i for i, v in enumerate(curve) if v >= target), None),
    }


def report():
    _, p, _, _, y, _ = trial.controls()
    u, v = p["conditional"], p["apply"]
    delta = (v - y) ** 2 - (u - y) ** 2
    np.testing.assert_allclose(
        delta, trial.invariant.task.benefit(1 - u, 1 - v, 1 - y), atol=1e-12, rtol=0
    )
    losses = {k: float(((a - y) ** 2).mean()) for k, a in p.items()}
    top = min(losses, key=losses.get)
    target = losses["apply"] - losses[top] + 0.0005
    ref = json.loads((root / "rtm-autoresearch-1007-internal.json").read_bytes())
    raw = b.fresh.read(trial.internal.direct.PATH)
    assert trial.digest(raw) == trial.task.pairs.prior.study.BILINEAR
    signals = {k: r["signal"] for k, r in raw["outputs"].items()}
    for m, r in ref["models"].items():
        path = root / f"rtm-autoresearch-1007-{m}.json.gz"
        assert b.decoder.sha256_file(path) == r["sha256"]
        s, checks = trial.internal.verify(m, b.fresh.read(path))
        assert checks["valid"]
        signals[m] = s["residual"]
    results = {k: compare(a, delta, target) for k, a in signals.items()}
    for k in raw["outputs"]:
        assert abs(results[k]["sign"] - (losses["apply"] - losses["pos_" + k])) < 1e-12
    return {
        "run": 1133,
        "original": trial.digest(ref),
        "controls": losses,
        "best": top,
        "required": target,
        "heldTargets": y.size,
        "newTargets": 0,
        "rows": results,
        "allInternalBelowTwo": all(
            results[m]["gain"][2] < target for m in ref["models"]
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

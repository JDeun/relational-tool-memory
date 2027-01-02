"""R5490. Retrospective per-outcome ceiling for causal writes on R5264."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_revision as study
import torch

source = study.source
REG = "3532f20c60eb3e483e50816f639e3eaac353a069"
DEST = source.ROOT / "rtm-autoresearch-5490-confirmation-envelope.json"
GROUPS = {
    "internal": list(range(5)),
    "direct": list(range(5, 10)),
    "internalOff": [*range(5), 10],
    "directOff": [*range(5, 10), 10],
    "internalFirst": [*range(5), 12],
    "directFirst": [*range(5, 10), 12],
    "all": list(range(12)),
    "allFirst": list(range(13)),
}
PAD = 1e-10


def optimize(r, d, w):
    """Distance to correct class is clip(r-alpha*d,0,1)."""
    if not (
        r.shape == d.shape == w.shape
        and r.ndim == 1
        and (w >= 0).all()
        and (r >= 0).all()
        and (r <= 1).all()
        and np.isfinite([r, d, w]).all()
    ):
        raise ValueError("Invalid distances or weights")

    def score(alpha):
        return float(w @ (r * r - np.clip(r - alpha * d, 0.0, 1.0) ** 2))

    end = np.where(d > 0, 0.0, 1.0)
    time = np.divide(r - end, d, out=np.full_like(d, np.inf), where=d != 0)
    idx = np.flatnonzero(time <= 2)
    idx = idx[np.argsort(time[idx], kind="stable")]
    left = np.r_[0.0, time[idx]]
    right = np.r_[left[1:], 2.0]
    a = w * d * d
    b = w * r * d
    # At each clipping event remove the linear and quadratic terms. The row
    # contributes its value at the corresponding boundary thereafter.
    aa = a.sum() - np.r_[0.0, np.cumsum(a[idx])]
    bb = b.sum() - np.r_[0.0, np.cumsum(b[idx])]
    cc = np.r_[0.0, np.cumsum(w[idx] * (r[idx] ** 2 - end[idx] ** 2))]
    optimum = np.clip(np.divide(bb, aa, out=left.copy(), where=aa > 0), left, right)
    points = np.stack([left, right, optimum])
    gains = cc + points * (2 * bb - points * aa)
    best = float(points.ravel()[gains.argmax()])
    peak = score(best)
    error = abs(peak - gains.max())
    if error > 1e-12 or score(1) > peak + 1e-12:
        raise ArithmeticError(error)
    return {
        "single": score(1.0),
        "alpha": best,
        "peak": peak,
        "error": float(error),
        "knots": len(np.unique(time[idx])),
    }


def capture(t, panel, d, labels, index, score, params):
    original = study.blend
    rows = []

    def observe(*args):
        pred = original(*args)
        rows.append(pred)
        return pred

    with patch.object(study, "blend", observe):
        total, _, _ = study.evaluate(t, panel, d, labels, index, score, params)
    assert len(rows) == 55
    q = np.stack(rows).reshape(5, 11, 3, -1)
    h, _, k = d["index"]
    y = labels["y"][h, k]
    p = d["first"]
    first = np.broadcast_to(p, (5, 1, 3, len(p)))
    pred = np.concatenate([q, d["pred"][0, :, :, 2][:, None], first], axis=1)
    r = abs(y - p)
    # Maximize the signed improvement in the direction of the correct label.
    direction = np.where(y, 1.0, -1.0)
    step = direction * (pred - p)
    wt = d["mass"].sum(1).transpose(0, 2, 1) * d["weight"] / (5 * 4 * 4 * 256 * 64)
    dist = np.broadcast_to(r, wt.shape)
    result = [dist.ravel(), wt.ravel()]
    for group in GROUPS.values():
        result.append(step[:, group].max(1).ravel())
    return np.stack(result), total


@torch.no_grad()
def report(root):
    prior = json.loads(study.DEST.read_text())
    assert prior["registration"] == source.REG and prior["reads"] == source.sha(
        study.refresh.DEST
    )
    assert (
        source.sha(source.DEST) == study.refresh.LOCK
        and source.sha(source.REFERENCE) == source.LOCK
    )
    meta, _, _, labs, load = study.side.dataset(root)
    params = study.setup()
    rows = []
    totals = np.zeros((4, 2, 2, 20, 12))
    with (
        np.load(source.DEST) as z,
        np.load(source.REFERENCE) as refs,
        np.load(study.refresh.DEST) as v,
    ):
        for i in range(4):
            panel = study.inputs(i, z, refs)
            for t in range(2):
                part, totals[i, t] = capture(
                    t,
                    panel,
                    load(i, t),
                    labs[i],
                    z[f"index{i}"],
                    v[f"scores{i}"],
                    params,
                )
                rows.append(part)
                print(i, t, flush=True)
    blocks = totals[..., :8, :].reshape(4, 2, 2, 2, 4, -1).transpose(
        0, 3, 1, 2, 4, 5
    ) / (32 * 64)
    guards = (
        totals[..., 8:, :].sum(0).reshape(2, 2, 2, 6, -1).transpose(2, 0, 1, 3, 4)
        / np.asarray(meta_counts(labs))[:, None, None, :, None]
    )
    errors = [
        float(abs(a - np.array(prior[k])).max())
        for k, a in (("blocks", blocks), ("guards", guards))
    ]
    assert max(errors) < 1e-12
    r, w, *steps = np.concatenate(rows, axis=1)
    results = {}
    base = np.r_[prior["means"], 0.0]
    for name, d in zip(GROUPS, steps, strict=True):
        result = optimize(r, d, w)
        assert result["single"] + 1e-12 >= base[GROUPS[name]].max()
        results[name] = {
            **result,
            "singleBelow": result["single"] + PAD < meta["target"],
            "peakBelow": result["peak"] + PAD < meta["target"],
        }
        print(name, result, flush=True)
    return {
        "run": 5490,
        "registration": REG,
        "source": "R5264 retrospective outcome selection",
        "prior": source.sha(study.DEST),
        "errors": errors,
        "target": meta["target"],
        "pad": PAD,
        "groups": GROUPS,
        "names": [*study.METHODS, "first"],
        "results": results,
        "rows": len(r),
    }


def meta_counts(labs):
    return sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    torch.set_num_threads(1)
    study.cache.write(DEST, report(ap.parse_args().root))

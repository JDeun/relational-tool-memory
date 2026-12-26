"""R1179–81. Paired horizon sensitivity and persistence tests on development only."""

import argparse
import json

import numpy as np
import rtm_link_persistence as study
import torch

test = study.test
LOCK = "26c4cca48acec95cb0fb39307c6af6561a4c269113ac97db5167be641da714ab"


def verified(m, key):
    doc = test.b.fresh.read(study.path(m))
    assert test.digest(doc) == key and doc == study.prepare(m)
    return {name: np.array(v) for name, v in doc["outputs"].items()}


def influence(gain):
    a = np.asarray(gain).reshape(64, -1).mean(1)
    leave = (a.sum() - a) / 63
    top = np.sort(abs(a))[-5:].sum()
    return {
        "mean": float(a.mean()),
        "minimum": float(leave.min()),
        "maximum": float(leave.max()),
        "top5": float(top / abs(a).sum()) if top else None,
        "units": a.tolist(),
    }


def sensitivity(gain, phase, k):
    d = gain.reshape(-1, 64)
    a = phase.reshape(-1, 64)
    plans = test.b.fresh.read(study.recall.study.archive(None))
    assert test.digest(plans) == study.recall.audit.stream.DIRECT
    take = np.array([v["take"] for v in plans["plans"]])
    idx = take[:, :64] if k == "pairs" else take[:, 64:] - 128
    estimated = float(d[idx, -1].mean())
    before = json.loads((test.root / "rtm-autoresearch-1176-direct.json").read_bytes())[
        k
    ]["policies"]
    old = before["keep"]["mean"]["clean"] - before["ignore"]["mean"]["clean"]
    assert abs(estimated - old) < 1e-12
    phases = {}
    for i, name in enumerate(("stable", "rule", "fault", "return")):
        mask = np.minimum(a, 3) == i
        if mask.any():
            phases[name] = {"count": int(mask.sum()), "mean": float(d[mask].mean())}
    assert sum(r["count"] for r in phases.values()) == d.size
    return {
        "all": influence(d),
        "last": influence(d[:, -1]),
        "priorLast": estimated,
        "stages": phases,
        "quarters": [influence(z) for z in np.split(d, 4, axis=1)],
    }


def compare(values, primary):
    avg = {k: float(v.mean()) for k, v in values.items()}
    best = min(sorted(set(avg) - {primary}), key=avg.get)
    delta = (values[best] - values[primary]).reshape(64, -1).mean(1)
    idx = np.random.default_rng(118100).integers(0, 64, (10000, 64))
    ci = np.quantile(delta[idx].mean(1), [0.025, 0.975]).tolist()
    return {
        "brier": avg,
        "primary": primary,
        "best": best,
        "gain": float(delta.mean()),
        "ci": ci,
        "pass": bool(delta.mean() >= 0.0005 and ci[0] > 0),
    }


def report(m, lock, inp, base):
    primary = (m or "off") + "_active"
    outputs = base | verified(m, lock) if m else base
    result = {}
    for k, sl in (("pairs", slice(0, 8192)), ("mixed", slice(8192, None))):
        _, y, phase = inp[k]
        losses = {
            name: (p[sl].reshape(y.shape) - y) ** 2 for name, p in outputs.items()
        }
        result[k] = compare(losses, primary)
        if not m:
            result[k]["ignoreGain"] = sensitivity(
                losses["off_full"] - losses["off_prior"], phase, k
            )
        else:
            result[k]["vsOff"] = float((losses["off_active"] - losses[primary]).mean())
    return {
        "run": 1181 if m else 1180,
        "direct": LOCK,
        "model": m,
        "forecast": lock,
        "newTargets": 0,
        "pass": all(v["pass"] for v in result.values()),
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=test.prior.MODELS)
    parser.add_argument("--digest")
    args = parser.parse_args()
    assert bool(args.model) == bool(args.digest)
    inp = test.data.score.controls()
    test.b.decoder.print_report(
        report(args.model, args.digest, inp, verified(None, LOCK))
    )

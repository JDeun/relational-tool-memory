"""R1344. Evaluate hidden-provenance policies on signed histories."""

import argparse
import json

import numpy as np
import rtm_trust_blind_record as study
import torch

trial, b = study.trial, study.b


def indices(matched):
    order = np.stack(
        [np.flatnonzero((matched == x).ravel()) for x in (True, False)], axis=1
    )
    assert matched.shape == (4, 32) and (matched.reshape(4, 2, 16).sum(2) == 8).all()
    return order.reshape(4, 2, 8, 2).transpose(0, 1, 3, 2).reshape(-1)


def draws():
    rng = np.random.default_rng(134401)
    counts = np.empty((50000, 128), dtype=np.int8)
    for start in range(0, 128, 8):
        samples = rng.integers(8, size=(50000, 8))
        counts[:, start : start + 8] = (samples[:, :, None] == np.arange(8)).sum(1)
    assert (counts.reshape(-1, 16, 8).sum(2) == 8).all()
    return counts.astype(float) / 128


def compare(delta, order, counts):
    per = delta.mean(-1).ravel()[order]
    return {
        "gain": float(per.mean()),
        "families": per.reshape(4, 32).mean(1).tolist(),
        "bounds": np.quantile(counts @ per, [0.025, 0.975]).tolist(),
    }


def returns(w):
    earlier = np.maximum.accumulate(w <= 0.2, axis=-1)
    return {
        "histories": len(w),
        "suspended": int(earlier[:, -1].sum()),
        "resumed": int((earlier & (w >= 0.8)).any(-1).sum()),
    }


def grade(y, matched, weight, arms, counts):
    order = indices(matched)
    assert all(
        p.shape == y.shape == (4, 32, 64) and p.min() >= 0 and p.max() <= 1
        for p in arms.values()
    )
    oracle = np.where(matched[..., None], arms["force"], arms["ignore"])
    costs = {k: (p - y) ** 2 for k, p in arms.items()}
    main = costs[study.PRIMARY]
    vs = {
        k: compare(x - main, order, counts)
        for k, x in costs.items()
        if k != study.PRIMARY
    }
    known = (oracle - y) ** 2
    loss = main - known
    details = {}
    for label, mask in (("matched", matched), ("wrong", ~matched)):
        x = loss[mask]
        details[label] = {
            "excess": float(x.mean()),
            "early": float(x[:, :8].mean()),
            "later": float(x[:, 8:].mean()),
            "families": x.reshape(4, 16, 64).mean((1, 2)).tolist(),
            "trust": returns(weight[mask]),
        }
    ok = all(
        d["gain"] >= 0.0005 and d["bounds"][0] > 0 and min(d["families"]) > 0
        for d in vs.values()
    )
    return {
        "vs": vs,
        "brier": {k: float(x.mean()) for k, x in (costs | {"known": known}).items()},
        "windows": {
            k: [float(x[..., :8].mean()), float(x[..., 8:].mean())]
            for k, x in (costs | {"known": known}).items()
        },
        "weightBrier": float(((weight - matched[..., None]) ** 2).mean()),
        "details": details,
        "pass": ok and all(d["excess"] <= 0.0005 for d in details.values()),
    }


def report(lock):
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == lock and doc["observations"] == study.LOCK
    items, controls, _, key = trial.load()
    ref = json.loads(
        (trial.trial.root / "rtm-autoresearch-1324-trial.json").read_bytes()
    )
    assert key == ref["commitment"] == study.diag.KEY
    head = trial.verify.publication([trial.SEAL, *trial.files()], ref["publication"])
    truth = []
    for item in items:
        v = item["version"]
        path = trial.target(v)
        assert trial.sha(path) == ref["targets"][str(v)]
        raw = b.fresh.read(path)
        assert raw["publication"] == head
        truth.append(trial.decode(v, item, raw, key)[0])
    y = np.stack(truth)
    on = np.asarray([e["force"] for e in items])
    off = controls["ignore"]
    matched = np.array([e["matched"] for e in items], bool)
    np.testing.assert_array_equal(
        np.where(matched[..., None], on, off), controls["age_both"]
    )
    policies = study.policies(np.asarray(doc["delta"]))
    pred = {k: np.array(v) for k, v in doc["predictions"].items()}
    assert policies.keys() == pred.keys()
    for k, w in policies.items():
        np.testing.assert_allclose(w * on + (1 - w) * off, pred[k], rtol=0, atol=1e-10)
    weight = policies[study.PRIMARY]
    np.testing.assert_array_equal(weight, doc["weight"])
    counts = draws()
    panels = {}
    for k, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        panels[k] = grade(
            y[sl], matched[sl], weight[sl], {a: x[sl] for a, x in pred.items()}, counts
        )
    return {
        "run": 1344,
        "predictions": lock,
        "primary": study.PRIMARY,
        "newTargets": 0,
        "eligible": False,
        "panels": panels,
        "pass": all(z["pass"] for z in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    b.decoder.print_report(report(parser.parse_args().predictions))

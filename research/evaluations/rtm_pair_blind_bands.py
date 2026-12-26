"""R890. Replicate adoption and rejection bands using the sealed noisy-state forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_blind_score as primary
import torch

trial = primary.trial
b = trial.b
PATH = trial.ROOT / "rtm-autoresearch-890-commitment.json"


def forecasts(sets):
    x = np.asarray([r["x"] for r in sets]).reshape(128, 8, 16)
    r, off, on, p = trial.choice.decode(x)
    np.testing.assert_allclose(p, off + (on - off) * r, rtol=0, atol=1e-12)
    return {"trust": r, "drop": off, "use": on, "mix": p, "rule": np.where(r < 0.2, off, np.where(r > 0.8, on, p))}


def paired(mask, difference):
    assert mask.shape == difference.shape == (128, 8)
    if not mask.any():
        return {"mean": None, "bounds": None, "valid": 0, "pass": False}
    count = mask.reshape(4, 4, 64).sum(-1)
    total = (mask * difference).reshape(4, 4, 64).sum(-1)
    draw = np.random.default_rng(89001).integers(4, size=(50000, 4, 4))
    indices = np.arange(4)[None, :, None], draw
    denom = count[indices].sum((1, 2))
    num = total[indices].sum((1, 2))
    valid = denom > 0
    lo, hi = np.quantile(num[valid] / denom[valid], [0.025, 0.975])
    return {
        "mean": float(total.sum() / count.sum()),
        "bounds": [float(lo), float(hi)],
        "valid": int(valid.sum()),
        "pass": bool(mask.any(1).sum() >= 8 and valid.all() and lo > 0),
    }


def stats(p, y, truth):
    r = p["trust"]
    flags = np.broadcast_to(truth[:, None], r.shape)
    loss = {k: (v - y) ** 2 for k, v in p.items() if k != "trust"}
    low, high = r < 0.2, r > 0.8
    masks = {"low": low, "middle": ~(low | high), "high": high}
    groups = {}
    for k, mask in masks.items():

        def mean(x, mask=mask):
            return float(x[mask].mean()) if mask.any() else None

        groups[k] = {
            "n": int(mask.sum()),
            "environments": int(mask.any(1).sum()),
            "trust": mean(r),
            "fractionMatched": mean(flags),
            "brier": {key: mean(v) for key, v in loss.items()},
        }
    comparisons = {
        "lowDrop": paired(low, loss["use"] - loss["drop"]),
        "middleVsDrop": paired(masks["middle"], loss["drop"] - loss["mix"]),
        "middleVsUse": paired(masks["middle"], loss["use"] - loss["mix"]),
        "highUse": paired(high, loss["drop"] - loss["use"]),
    }
    paths = {}
    for key, old, new in (("return", low, high), ("withdraw", high, low)):
        ids = old[:, 0] & new[:, 1:].any(1)
        paths[key] = {"environments": int(ids.sum()), "matched": int(truth[ids].sum())}
    return {
        "bands": groups,
        "comparisons": comparisons,
        "transitions": paths,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "ruleGain": paired(np.ones_like(low), loss["mix"] - loss["rule"]),
        "pass": all(d["pass"] for d in comparisons.values()),
    }


def run(commit):
    s, key = trial.published()
    pred = forecasts(s["sets"])
    seal = {
        "parent": key,
        "forecasts": trial.digest({k: v.tolist() for k, v in pred.items()}),
        "code": b.decoder.sha256_file(Path(__file__)),
    }
    if commit:
        assert not PATH.exists() and not any(trial.outcome_path(v).exists() for v in trial.inputs.VERSIONS)
        PATH.write_text(json.dumps(seal, sort_keys=True, indent=2) + "\n")
        return seal
    assert seal == json.loads(PATH.read_bytes())
    obs = trial.observations(s)
    labels = []
    for v in trial.inputs.VERSIONS:
        arc = b.fresh.read(trial.outcome_path(v))
        assert arc["seal"] == key and arc["run"] == v
        with trial.blind.active(v):
            labels.append(trial.signed.study.run.outcomes(arc | {"sealed": s["entries"][str(v)]})[:, :8])
    return {
        "run": 890,
        "newTargets": 0,
        "heldTargets": 1024,
        "simulatedNotices": True,
        **seal,
        **stats(pred, np.concatenate(labels), obs["truth"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--commit", action="store_true")
    torch.set_num_threads(1)
    b.decoder.print_report(run(p.parse_args().commit))

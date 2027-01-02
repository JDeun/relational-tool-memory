"""R1654. Decode archived signed outcomes only after sign-rule forecasts are frozen."""

import json
import sys

import numpy as np
import rtm_age_panel_trial as archive
import rtm_trust_sign_transfer as trial
import torch

b, seal = trial.b, trial.seal
score = seal.score


def assess(items, models, preds, y, phase, counts):
    matched = np.array([item["matched"] for item in items], bool)

    def take(a):
        return np.asarray(a)[matched].reshape(4, 2, 8, 64)

    base = {
        k: np.array([item["predictions"][k] for item in items])
        for k in items[0]["predictions"]
    }
    assert len(base) == 17
    np.testing.assert_allclose(base[score.DIRECT], preds["off"], atol=1e-12, rtol=0)
    values = preds | base | models
    assert len(values) == 53
    error = {k: (v - y) ** 2 for k, v in values.items()}
    refs = [k for k in values if not k.startswith(tuple(seal.MODELS)) or k in models]
    assert len(refs) == 38
    full = np.ones((4, 2, 8, 64), bool)
    stable = np.broadcast_to((np.arange(2) == 1)[None, :, None, None], full.shape)
    novel = np.asarray([item["data"]["novel"] for item in items], bool).reshape(4, 32)
    masks = {
        "dynamic": ~stable,
        "stable": stable,
        "novel": take(np.broadcast_to(novel[..., None], y.shape)),
    }
    masks.update({k: take(phase) == i for i, k in enumerate(score.NAMES) if i > 0})

    def test(m):
        loss = error[m + "_sign"]
        vs = {
            k: score.compare(take(error[k] - loss), full, counts)
            for k in refs + [m + "_reverse"]
        }
        delta = error["off"] - loss
        parts = {
            k: score.compare(take(delta), mask, counts) for k, mask in masks.items()
        }
        wrong = float(delta[~matched].mean())
        return {
            "best": min(refs, key=lambda k: vs[k]["gain"]),
            "vs": vs,
            "phases": parts,
            "mismatchedGain": wrong,
            "pass": all(score.better(vs[k]) for k in refs)
            and wrong >= 0
            and all(z["n"] > 0 and z["gain"] >= 0 for z in parts.values()),
        }

    return {
        "matched": int(matched.sum() * 64),
        "brier": {k: float(take(v).mean()) for k, v in error.items()},
        "tests": {m: test(m) for m in seal.MODELS},
    }


def report(lock):
    assert b.decoder.sha256_file(trial.PATH) == lock
    items, models, key = seal.load()
    with np.load(trial.PATH, allow_pickle=False) as f:
        assert str(f["commitment"]) == key
        p = f["predictions"][..., 1].sum(-1).reshape(33, 8, 32, 64)
        names = f["names"].tolist()
    prior = json.loads((seal.root / "rtm-autoresearch-1044-trial.json").read_bytes())
    assert prior["commitment"] == key
    out = {}
    counts = score.draws()
    for name, start in (("usual", 0), ("shifted", 4)):
        sl = slice(start, start + 4)
        records = []
        for item in items[sl]:
            v = item["version"]
            path = seal.target(v)
            assert seal.sha(path) == prior["outcomes"][str(v)]["sha256"]
            records.append(archive.decode(v, item, b.fresh.read(path), key))
        y, phase = map(np.stack, zip(*records, strict=True))
        old = {m: np.asarray(v["predictions"])[sl] for m, v in models.items()}
        new = dict(zip(names, p[:, sl], strict=True))
        panel = assess(items[sl], old, new, y, phase, counts)
        for k, v in prior["panels"][name]["brier"].items():
            # R1044 also forced the recorded source on mismatched rows.
            # seal.inputs already proves force == age_both on all matched rows.
            label = score.DIRECT if k == "force" else k
            assert abs(panel["brier"][label] - v) < 1e-12
        out[name] = panel
    return {
        "run": 1654,
        "source": lock,
        "archive": key,
        "newTargets": 0,
        "heldTargets": 16384,
        "panels": out,
        "primary": trial.rule.PRIMARY,
        "pass": all(v["tests"]["qwen-2b"]["pass"] for v in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report(sys.argv[1]))

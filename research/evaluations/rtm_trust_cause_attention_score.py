"""R1670. Evaluate the four-way attention reader against frozen and compute controls."""

import json
import sys

import numpy as np
import rtm_trust_cause_attention_fit as fit
import rtm_trust_reliability_receiver_score as receiver
import torch

seal = fit.seal
root = seal.root
score = seal.score
RECEIVER = "5e2be639233414fc693903f091713153594ef1c81cb4b047417f5b90fc7e2fb3"


def reference():
    trial = receiver.trial
    assert seal.sha(trial.PATH) == RECEIVER
    ref = json.loads((root / "rtm-autoresearch-1667-receiver.json").read_bytes())
    assert ref["source"] == RECEIVER
    with np.load(trial.PATH, allow_pickle=False) as f:
        rows = f["readers"].tolist()
        pred = f["forecasts"][:, 0].reshape(6, 5, 8, 32, 64)
    for name, key, sl, names, args in receiver.source.inputs(trial.LOCK):
        assert names == rows and ref["archive"] == key
        items, y, phase, old, _, _, direct, _, counts = args
        controls = direct.copy()
        for j, m in enumerate(names):
            if m in trial.mix.bounds.REFERENCE:
                for k, mode in enumerate(trial.MODES[:2]):
                    controls[m + "_" + mode] = old[m][0, k]
                for k in (0, 1, 2):
                    controls["receiver_" + m + "_" + trial.MODES[k]] = pred[j, k, sl]
            controls["receiver_" + m + "_proxy"] = pred[j, 4, sl]
        prior = ref["panels"][name]["direct"]
        valid = np.array([e["matched"] for e in items], bool)
        assert len(controls) == 80 and set(controls) == set(prior)
        for k, v in controls.items():
            assert abs(((v - y) ** 2)[valid].mean() - prior[k]) < 1e-12
        yield name, key, sl, (items, y, phase, controls, counts)


def evaluate(items, y, phase, controls, counts, forecasts, *, expected=88):
    valid = np.array([e["matched"] for e in items], bool)
    assert (valid.reshape(4, 2, 16).sum(-1) == 8).all()

    def take(v):
        return v[valid].reshape(4, 2, 8, 64)

    ph = take(phase)
    full = np.ones_like(ph, bool)
    stable = np.broadcast_to(np.array([False, True])[None, :, None, None], ph.shape)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(4, 32, -1)[
        ..., 0
    ]
    masks = {
        "stable": stable,
        "dynamic": ~stable,
        "novel": take(np.broadcast_to(novel[..., None], y.shape)),
    }
    masks.update({k: ph == i for i, k in enumerate(score.NAMES)})
    np.testing.assert_allclose(
        forecasts["no_relation"], controls["age_both"], atol=1e-10, rtol=0
    )
    values = controls | forecasts
    assert len(values) == expected
    losses = {k: (v - y) ** 2 for k, v in values.items()}
    means = {k: float(v[valid].mean()) for k, v in losses.items()}
    refs = [k for k in values if k != "internal"]
    vs = {
        k: score.compare(take(losses[k] - losses["internal"]), full, counts)
        for k in refs
    }
    parts = {}
    for k in forecasts:
        delta = losses["age_both"] - losses[k]
        parts[k] = {
            "mismatch": float(delta[~valid].mean()),
            "groups": {
                g: score.compare(take(delta), mask, counts) for g, mask in masks.items()
            },
        }
    groups = parts["internal"]["groups"]
    ok = (
        all(score.better(v) for v in vs.values())
        and parts["internal"]["mismatch"] >= 0
        and groups["changedRule"]["bounds"][0] > 0
        and all(
            v["n"] > 0 and v["gain"] >= 0
            for k, v in groups.items()
            if k != "unaffected"
        )
    )
    return {
        "brier": means,
        "vs": vs,
        "parts": parts,
        "bestOriginal": min(controls, key=means.get),
        "best": min(refs, key=means.get),
        "pass": bool(ok),
    }


def read(fit, lock):
    assert seal.sha(fit.PATH) == lock
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["names"]) == fit.ARMS
            and str(f["training"]) == seal.fixed.direct.SOURCE
        )
        source = str(f["source"])
        assert f["matrix"].shape == (5, 2, 8, 8) and np.all(
            np.linalg.norm(f["matrix"], axis=(2, 3)) > 0
        )
        assert f["losses"].shape == (5, 512) and np.isfinite(f["losses"]).all()
        assert max(json.loads(str(f["checks"])).values()) <= 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        z = f["joint"]
        assert z.shape == (8, 16384, 4, 2) and 0 <= z.min() <= z.max() <= 1 + 1e-12
        np.testing.assert_allclose(z.sum((-1, -2)), 1, atol=1e-10, rtol=0)
        p = z[..., 1].sum(-1).reshape(8, 8, 32, 64)
    return source, p


def report(lock):
    source, p = read(fit, lock)
    panels = {}
    for name, key, sl, args in reference():
        assert key == source
        vals = dict(zip(fit.ARMS, p[:, sl], strict=True))
        panels[name] = evaluate(*args, vals)
    return {
        "run": 1670,
        "archive": source,
        "source": lock,
        "primary": "internal",
        "newTargets": 0,
        "panels": panels,
        "pass": all(p["pass"] for p in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    fit.net.b.decoder.print_report(report(sys.argv[1]))

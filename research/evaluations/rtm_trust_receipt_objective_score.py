"""R1800. Separate direct controls from transfer references using extra labels."""

import json
import sys

import numpy as np
import rtm_trust_receipt_calibrate as transfer
import rtm_trust_receipt_objective as trial
import torch

source, tool, data = transfer.source, transfer.tool, transfer.data
EXTRA = "aa0a1d17cd5523abd7fc03e46d5519a673d296455c9671efd0e0fb9083d0f229"
NAMES = tuple("base_" + k for k in tool.NAMES) + trial.NAMES
REF = "adb60cb560f551cfa36d514389677c3e4d381e81c2d37cdb4ee0589e63f64834"


def check(f, g, key, base):
    z = f[key]
    x = trial.head.encode(z)
    ctx = trial.context(z, f[key + "Weight"])
    p = g[key]
    assert p.shape == (3, len(trial.NAMES), 2, 256, 7) and 0 <= p.min() <= p.max() <= 1
    for i, k in enumerate(trial.NAMES):
        s = torch.from_numpy(g[key + "Offset"][i].ravel())
        if k in ("off", "no_episode", "no_relation"):
            np.testing.assert_allclose(s.numpy(), 0.0, atol=1e-10, rtol=0)
            np.testing.assert_allclose(
                p[:, i], base[:, tool.NAMES.index("weight")], rtol=0, atol=1e-10
            )
        elif k in ("direct", "nonlinear", "norm", "constant"):
            w = torch.from_numpy(g[k + "W"])
            torch.testing.assert_close(
                s, trial.correction(None, x, w, k), rtol=0, atol=1e-10
            )
        np.testing.assert_allclose(
            p[:, i].reshape(3, -1), trial.predict(ctx, s).numpy(), rtol=0, atol=1e-12
        )
    return p


def panel(pred, extra, y, e, matched, counts):
    assert matched.shape == (128,) and (matched.reshape(4, 2, 16).sum(-1) == 8).all()
    costs = {k: source.loss(p, y, e) for k, p in zip(NAMES, pred, strict=True)}
    rows = {
        k: {
            "brier": float(v[matched].mean()),
            "mismatchBrier": float(v[~matched].mean()),
        }
        for k, v in costs.items()
    }

    def compare(v):
        return source.grade.compare((v - costs["internal"])[matched], counts)

    vs = {k: compare(v) for k, v in costs.items() if k != "internal"}
    refs = {
        k: compare(source.loss(p, y, e))
        for k, p in zip(transfer.NAMES, extra, strict=True)
    }
    mismatch = source.grade.compare(
        (costs["base_weight"] - costs["internal"])[~matched], counts
    )
    return {
        "rows": rows,
        "vs": vs,
        "extraLabelReferences": refs,
        "mismatchVsWeight": mismatch,
        "pass": mismatch["gain"] >= 0 and all(v["better"] for v in vs.values()),
    }


def report(lock):
    path = data.root / "rtm-autoresearch-1795-tools.json"
    assert data.seal.sha(trial.PATH) == lock and data.seal.sha(path) == REF
    assert (
        data.seal.sha(data.PATH) == trial.head.LOCK
        and data.seal.sha(tool.PATH) == transfer.LOCK
        and data.seal.sha(transfer.PATH) == EXTRA
    )
    ref = json.loads(path.read_text())
    counts = source.grade.score.draws()
    results = {}
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(trial.PATH, allow_pickle=False) as g,
        np.load(tool.PATH, allow_pickle=False) as h,
        np.load(transfer.PATH, allow_pickle=False) as t,
    ):
        assert tuple(g["names"]) == trial.NAMES and str(g["inputs"]) == trial.head.LOCK
        assert str(g["training"]) == trial.head.base.seal.fixed.direct.SOURCE
        np.testing.assert_array_equal(g["order"], trial.head.order())
        np.testing.assert_array_equal(g["ordinary"], [6, 248320, 0])
        np.testing.assert_array_equal(g["rates"], tool.RATES)
        assert g["checks"][:2].max() <= 1e-8 and g["checks"][2:].max() <= 1e-10
        for k in trial.KINDS:
            assert (
                g[k + "Grad"] > 0
                and g[k + "Trace"].shape == (448,)
                and np.isfinite(g[k + "Trace"]).all()
            )
        for key in tool.KEYS:
            base = h[key]
            current = check(f, g, key, base)
            y, matched = source.targets(key, f)
            pred = np.concatenate([base, current], axis=1)
            for phase, start in (("usual", 0), ("shifted", 128)):
                name = key + "_" + phase
                sl = slice(start, start + 128)
                results[name] = {}
                for e, p, extra in zip(tool.RATES, pred, t[key], strict=True):
                    out = panel(
                        p[:, :, sl], extra[:, :, sl], y[sl], e, matched[sl], counts
                    )
                    for k in tool.NAMES:
                        assert (
                            out["rows"]["base_" + k]
                            == ref["panels"][name][str(e)]["rows"][k]
                        )
                    results[name][str(e)] = out
    return {
        "run": 1800,
        "source": lock,
        "reference": REF,
        "extra": EXTRA,
        "newTargets": 0,
        "exploratory": True,
        "primary": "internal",
        "primaryRate": 0.1,
        "panels": results,
        "betterThanWeightAtTen": sum(
            v["0.1"]["vs"]["base_weight"]["gain"] > 0 for v in results.values()
        ),
        "pass": all(p["pass"] for v in results.values() for p in v.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

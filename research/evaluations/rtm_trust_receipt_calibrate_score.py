"""R1798. Test cross-pool calibration against both original and calibrated controls."""

import json
import sys

import numpy as np
import rtm_trust_receipt_calibrate as fit
import torch

source, tool, data = fit.source, fit.tool, fit.data
NAMES = tool.NAMES + fit.NAMES
PRIMARY = "cal_internal"
REF = "adb60cb560f551cfa36d514389677c3e4d381e81c2d37cdb4ee0589e63f64834"


def panel(pred, y, e, matched, counts):
    assert matched.shape == (128,) and (matched.reshape(4, 2, 16).sum(-1) == 8).all()
    costs = {k: source.loss(p, y, e) for k, p in zip(NAMES, pred, strict=True)}
    rows = {
        k: {
            "brier": float(v[matched].mean()),
            "mismatchBrier": float(v[~matched].mean()),
        }
        for k, v in costs.items()
    }

    def contrasts(mask):
        return {
            k: source.grade.compare((v - costs[PRIMARY])[mask], counts)
            for k, v in costs.items()
            if k != PRIMARY
        }

    vs = contrasts(matched)
    mismatch = contrasts(~matched)
    safe = all(mismatch[k]["gain"] >= 0 for k in ("weight", "cal_weight"))
    return {
        "rows": rows,
        "vs": vs,
        "mismatch": mismatch,
        "safe": safe,
        "pass": safe and all(v["better"] for v in vs.values()),
    }


def report(lock):
    path = data.root / "rtm-autoresearch-1795-tools.json"
    assert data.seal.sha(fit.PATH) == lock and data.seal.sha(path) == REF
    ref = json.loads(path.read_text())
    assert ref["source"] == fit.LOCK
    expected = fit.prepare()
    counts = source.grade.score.draws()
    results = {}
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(tool.PATH, allow_pickle=False) as g,
        np.load(fit.PATH, allow_pickle=False) as h,
    ):
        for k, v in expected.items():
            np.testing.assert_array_equal(h[k], v)
        for key in tool.KEYS:
            y, matched = source.targets(key, f)
            pred = np.concatenate([g[key], h[key]], axis=1)
            assert pred.shape == (3, len(NAMES), 2, 256, 7)
            for phase, start in (("usual", 0), ("shifted", 128)):
                name = key + "_" + phase
                sl = slice(start, start + 128)
                results[name] = {}
                for e, p in zip(tool.RATES, pred, strict=True):
                    out = panel(p[:, :, sl], y[sl], e, matched[sl], counts)
                    for k in tool.NAMES:
                        assert out["rows"][k] == ref["panels"][name][str(e)]["rows"][k]
                    results[name][str(e)] = out
    return {
        "run": 1798,
        "source": lock,
        "reference": REF,
        "newTargets": 0,
        "exploratory": True,
        "primary": PRIMARY,
        "primaryTransfer": "old_to_new",
        "primaryRate": 0.1,
        "panels": results,
        "beatsRawAtOne": all(
            v["0.01"]["vs"]["internal"]["gain"] > 0 for v in results.values()
        ),
        "beatsCalWeightAtTen": all(
            v["0.1"]["vs"]["cal_weight"]["gain"] > 0 for v in results.values()
        ),
        "pass": all(p["pass"] for v in results.values() for p in v.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

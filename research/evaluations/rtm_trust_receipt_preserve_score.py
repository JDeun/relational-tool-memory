"""R1815. Evaluate prior-preserving reads on three already opened datasets."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_trust_receipt_holdout_trial as test
import rtm_trust_receipt_preserve as study
import torch

score, seal = test.score, test.seal
data, trial, head = study.data, study.trial, study.head
NAMES = (
    tuple("prior_" + k if k in trial.NAMES else k for k in score.NAMES) + trial.NAMES
)
DEV = "b11be82f59fa5f310610d554b78a69e6a3e0da6058e8484d6f47635b4d85a040"
FRESH = "fb86ce67b0e56ac735360cfe19d52cbe10dfbd389e6fe32a5e4703f3e10fd05d"


def pools():
    path = data.root / "rtm-autoresearch-1800-objective.json"
    assert seal.sha(path) == DEV and seal.sha(trial.PATH) == study.frozen.LOCK
    assert (
        seal.sha(score.tool.PATH) == score.transfer.LOCK
        and seal.sha(score.transfer.PATH) == score.EXTRA
    )
    ref = json.loads(path.read_text())["panels"]
    with (
        np.load(data.PATH, allow_pickle=False) as f,
        np.load(score.tool.PATH, allow_pickle=False) as b,
        np.load(trial.PATH, allow_pickle=False) as p,
        np.load(score.transfer.PATH, allow_pickle=False) as extra,
    ):
        for key in score.tool.KEYS:
            y, matched = score.source.targets(key, f)
            views = {k: ref[key + "_" + k] for k in ("usual", "shifted")}
            yield (
                key,
                np.concatenate([b[key], p[key]], axis=1),
                extra[key],
                y,
                matched,
                views,
            )
    path = data.root / "rtm-autoresearch-1810-holdout.json"
    assert seal.sha(path) == FRESH
    ref = json.loads(path.read_text())
    items, key, steps, p, extra = seal.load()
    assert key == ref["seal"]
    ys = []
    for item in items:
        v = item["version"]
        raw = seal.target(v)
        assert seal.sha(raw) == ref["source"][str(v)]["sha256"]
        ys.append(test.decode(item, data.b.fresh.read(raw), key)[0])
    matched = np.array([it["matched"] for it in items], bool).ravel()
    yield (
        "fresh",
        p,
        extra,
        np.take_along_axis(np.concatenate(ys), steps, axis=1),
        matched,
        ref["panels"],
    )


def validate(f, key, z, q):
    x = study.encode(z, q)
    ctx = study.context(z, q)
    p = f[key]
    assert p.shape == (3, len(trial.NAMES), 2, 256, 7)
    assert study.verify(z, q, p) == float(f[key + "Error"])
    for k, offset in zip(trial.NAMES, f[key + "Offset"], strict=True):
        s = torch.from_numpy(offset.ravel())
        torch.testing.assert_close(*s.chunk(2), atol=1e-10, rtol=0)
        if k in ("direct", "nonlinear", "norm", "constant", "off"):
            w = None if k == "off" else torch.from_numpy(f[k + "W"])
            torch.testing.assert_close(
                s, trial.correction(None, x, w, k), rtol=0, atol=1e-10
            )
        np.testing.assert_allclose(
            study.predict(ctx, s).numpy(),
            p[:, trial.NAMES.index(k)].reshape(3, -1),
            rtol=0,
            atol=1e-12,
        )
    return p


def report(lock):
    assert seal.sha(study.PATH) == lock and len(set(NAMES)) == len(NAMES) == 35
    rows, _ = study.inputs()
    counts = score.source.grade.score.draws()
    results = {}
    with np.load(study.PATH, allow_pickle=False) as f:
        assert (
            tuple(f["sources"]) == (head.LOCK, study.SOURCE)
            and tuple(f["names"]) == trial.NAMES
        )
        np.testing.assert_array_equal(f["order"], head.order())
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        assert f["checks"][:2].max() <= 1e-8 and f["checks"][2:].max() <= 1e-10
        for k in trial.KINDS:
            assert (
                f[k + "Grad"] > 0
                and f[k + "Trace"].shape == (448,)
                and np.isfinite(f[k + "Trace"]).all()
            )
        for key, prev, extra, y, matched, ref in pools():
            current = validate(f, key, *rows[key])
            all_pred = np.concatenate([prev, current], axis=1)
            for phase, start in (("usual", 0), ("shifted", 128)):
                sl = slice(start, start + 128)
                by_rate = {}
                for e, p, t in zip(score.tool.RATES, all_pred, extra, strict=True):
                    with patch.object(score, "NAMES", NAMES):
                        r = score.panel(
                            p[:, :, sl], t[:, :, sl], y[sl], e, matched[sl], counts
                        )
                    for j, k in enumerate(score.NAMES):
                        assert r["rows"][NAMES[j]] == ref[phase][str(e)]["rows"][k]
                    by_rate[str(e)] = r
                results[key + "_" + phase] = by_rate
    return {
        "run": 1815,
        "source": lock,
        "dev": DEV,
        "opened": FRESH,
        "exploratory": True,
        "newTargets": 0,
        "primaryRate": 0.1,
        "panels": results,
        "atTen": {
            k: sum(v["0.1"]["vs"][k]["gain"] > 0 for v in results.values())
            for k in ("prior_internal", "base_weight", "permuted", "direct")
        },
        "pass": all(r["pass"] for v in results.values() for r in v.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), allow_nan=False, sort_keys=True, indent=2))

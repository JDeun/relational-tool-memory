"""R2056. Paired out-of-fold development results, holding the calibrator fixed."""

import json
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_transfer_calibration as fit
import torch

basis = fit.basis
size = fit.size
trial = size.trial
reuse = size.reuse
CONTROLS = (
    "direct",
    "mlp",
    "ridge",
    "internal08",
    "internal2B",
    "distilled08",
    "distilled2B",
    "keep",
)
NAMES = (*fit.ARMS, *CONTROLS)


def reload(path, lock, build):
    assert basis.sha(path) == lock
    with np.load(path, allow_pickle=False) as f:
        source = str(f["source"])
        doc = build(source)
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            if np.issubdtype(v.dtype, np.floating):
                np.testing.assert_allclose(f[k], v, rtol=1e-10, atol=1e-12)
            else:
                np.testing.assert_array_equal(f[k], v)
        return source


def score(p, y, masks, draws, groups):
    assert p.shape == (len(NAMES), 384, 9, 64)
    risk = (p - y) ** 2
    mix = trial.trial.average(risk, reuse.W)
    raw = trial.trial.average(risk, trial.prior.WEIGHTS["original"])
    effects = {k: reuse.measure(risk[1] - risk[0], v, draws) for k, v in groups.items()}
    brier = dict(zip(NAMES, mix.mean((1, 2, 3)).tolist(), strict=True))
    with patch.object(trial.prior, "NAMES", NAMES):
        panels = [
            trial.prior.grade(
                mix[:, i],
                raw[:, i],
                {k: m[i] for k, m in masks.items()},
                draws[:, 128 * i : 128 * (i + 1)],
            )
            for i in range(3)
        ]
    change = [r["gains"]["erase"]["mean"] for r in panels]
    assert (
        abs(sum(v["contribution"] for v in effects.values()) - np.mean(change)) < 1e-12
    )
    mae = float(np.mean(np.abs(change)))
    passed = all(r["pass"] for r in panels)
    return {
        "brier": brier,
        "panels": panels,
        "pass": passed,
        "erasure": effects,
        "meanAbsolutePanelGap": mae,
        "predictionMet": mae < 0.0005 and not passed,
    }


def report(lock):
    fitted = reload(fit.PATH, lock, fit.prepare)
    source = reload(basis.PATH, fitted, basis.prepare)
    old = size.forecasts(source)[0]
    controls = old[[size.NAMES.index(k) for k in CONTROLS]]
    with np.load(fit.PATH, allow_pickle=False) as f:
        p = f["forecast"]
        assert (
            p.shape == (2, 4, 384, 9, 64) and p.min() >= -1e-12 and p.max() <= 1 + 1e-12
        )
        np.testing.assert_array_equal(f["fold"], np.arange(384) // 128)
    audit, left, right, _, _, _, groups = reuse.inputs()
    audit["max"]["crossfit"] = reuse.discrepancy(
        np.moveaxis(p, (0, 1), (-2, -1)), left, right, 1e-10
    )
    y, masks = trial.trial.evidence()
    draws = trial.prior.paired.draws()
    rows = {
        k: score(np.concatenate([a, controls]), y, masks, draws, groups)
        for k, a in zip(basis.SIZES, p, strict=True)
    }
    return {
        "run": 2056,
        "source": lock,
        "development": True,
        "newTargets": 0,
        "audit": audit,
        "rows": rows,
        "predictionMet": all(r["predictionMet"] for r in rows.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

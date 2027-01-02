"""R1864. Separate immediate from retained effects on tool and active-cause risk."""

import json
import sys

import numpy as np
import rtm_carry_probe_later as fit
import torch

prev = fit.previous


def report(lock):
    assert prev.b.decoder.sha256_file(fit.PATH) == lock
    predictions, check = prev.load()
    with np.load(fit.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == fit.MODES and str(f["source"]) == prev.LOCK
        law = f["law"].reshape(3, 3, 128, 64, 3, 2)
        assert f["withdrawal"].shape == (36,)
        positions = np.zeros((384, 64), bool)
        positions[np.arange(384)[:, None], f["steps"]] = True
        np.testing.assert_array_equal(positions.reshape(check.shape), check)
    pred = law[..., 1].sum(-1)
    np.testing.assert_allclose(pred[0], predictions[1, 4], atol=1e-12, rtol=0)
    _, _, matched, y, stage, novel = prev.direct.load()
    draws = prev.paired.draws()
    m = matched[..., None]
    active = np.isin(stage, [1, 2])
    masks = {
        "all": np.ones_like(check),
        "check": check,
        "other": ~check,
        "stable": stage == 0,
        "matched": np.broadcast_to(m, y.shape),
        "unmatched": np.broadcast_to(~m, y.shape),
        "novel": np.broadcast_to(novel[..., None], y.shape),
    }
    for i, k in enumerate(("change", "fault", "ruleReturn", "faultReturn"), 1):
        masks[k] = (stage == i) & m
    for k, s in (("check", check), ("other", ~check)):
        masks[k + "Matched"] = s & m
    risk = (pred - y) ** 2
    c = law[..., 1:, :].sum(-1)
    total = c.sum(-1)
    prob = np.divide(c[..., 0], total, out=np.full_like(total, 0.5), where=total > 0)
    loss = (prob - (stage == 1)) ** 2
    controls = (predictions - y) ** 2
    rows = {}
    for j, name in enumerate(fit.MODES):
        gain = {
            k: prev.paired.estimate(risk[0] - risk[j], draws, mask)
            for k, mask in masks.items()
        }
        contrast = {
            k: prev.paired.estimate(loss[0] - loss[j], draws, mask & active)
            for k, mask in masks.items()
            if (mask & active).any()
        }
        margins = {
            tag + "_" + mode: (r - risk[j]).mean((1, 2)).tolist()
            for tag, data in zip(("one", "five"), controls, strict=True)
            for mode, r in zip(fit.trial.MODES, data, strict=True)
        }
        margins["excursion"] = (risk[1] - risk[j]).mean((1, 2)).tolist()
        np.testing.assert_allclose(
            gain["all"]["mean"],
            (gain["check"]["mean"] + 7 * gain["other"]["mean"]) / 8,
            atol=1e-12,
            rtol=0,
        )
        rows[name] = {
            "brier": float(risk[j].mean()),
            "conditionalBrier": float(loss[j][m & active].mean()),
            "undefined": int(((total[j] == 0) & active).sum()),
            "toolGain": gain,
            "causeGain": contrast,
            "margins": margins,
        }
    primary = rows["limited"]
    g = primary["toolGain"]
    passed = (
        min(min(v) for v in primary["margins"].values()) >= 0.0005
        and g["all"]["bounds"][0] > 0
        and all(
            g[k]["mean"] >= 0
            for k in (
                "change",
                "fault",
                "ruleReturn",
                "faultReturn",
                "novel",
                "unmatched",
            )
        )
    )
    return {
        "run": 1864,
        "source": lock,
        "reference": prev.LOCK,
        "development": True,
        "newTargets": 0,
        "results": rows,
        "pass": bool(passed),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))

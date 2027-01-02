"""R1018. Certify the empirical limit of monotone restoration of a fixed discount."""

import json

import numpy as np
import rtm_monotone_limit as iso
import rtm_record_return_calibration as cal
import torch

b, digest, root = cal.b, cal.digest, cal.root


def inputs():
    old = b.fresh.read(cal.reuse.PATH)
    doc = b.fresh.read(cal.PATH)
    report = json.loads((root / "rtm-autoresearch-1015-calibration.json").read_bytes())
    assert (
        digest(doc) == report["forecasts"] and doc["source"] == digest(old) == cal.PRIOR
    )
    data, key, p, w, y, phase = cal.score.inputs()
    assert old["forecasts"] == key
    weights = {k: a.copy() for k, a in w.items()}
    for name, path, k, n in [
        ("paired", cal.reuse.paired.PATH, "paired", "1009-contrast"),
        ("state", cal.task.PATH, "recovered", "1011-direct"),
    ]:
        saved = b.fresh.read(path)
        assert (
            digest(saved)
            == json.loads((root / f"rtm-autoresearch-{n}.json").read_bytes())[
                "forecasts"
            ]
        )
        p[name] = np.asarray(saved["outputs"][k]["predictions"])
        w[name] = np.asarray(saved["outputs"][k]["discount"])
    rates = {"original": np.asarray(old["r"])}
    for name, r in (old["outputs"] | doc["outputs"]).items():
        p[name] = np.asarray(r["p"])
        w[name] = np.asarray(r["weight"])
        if "r" in r:
            rates[name] = np.asarray(r["r"])
    assert {k: float(((v - y) ** 2).mean()) for k, v in p.items()} == report["brier"]
    return data, p, w, weights, rates, y, phase, report


def report():
    iso.check()
    _, p, _, _, r, y, phase, previous = inputs()
    base = p["bilinear"]
    d = p["apply"] - base
    t = y - base
    best = min(previous["brier"], key=previous["brier"].get)

    def gains(alpha, eps):
        err = (t - alpha * d) ** 2
        return {
            name: float(((y - p[name]) ** 2 - err).mean()) + eps
            for name in ("apply", "bilinear", best)
        }

    results = {}
    for name in ("original", "calibrated", "evidence", "time"):
        x = r[name]
        f, err = iso.solve(x.ravel(), d.ravel(), t.ravel())
        assert 0 <= err < 1e-12
        z = f.reshape(t.shape)
        allowance = err + 1e-12
        for a in (0.0, 1.0, x):
            assert ((t - d * z) ** 2).mean() <= ((t - d * a) ** 2).mean() + allowance
        upper = gains(z, allowance)
        results[name] = {
            "levels": len(np.unique(f)),
            "gap": err,
            "upper": upper,
            "below": upper[best] < 0.0005,
        }
    return {
        "run": 1018,
        "source": previous["forecasts"],
        "heldTargets": 8192,
        "newTargets": 0,
        "best": best,
        "results": results,
        "exactReturn": gains(phase >= 3, 0),
        "exactChange": gains(phase != 1, 0),
        "diagnosticOnly": True,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

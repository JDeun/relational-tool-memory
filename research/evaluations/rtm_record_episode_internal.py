"""R1028. Compare fixed internal and direct residuals on the same episode odds."""

import argparse
from pathlib import Path

import numpy as np
import rtm_record_episode_pairs as pairs
import rtm_record_return_internal as old
import torch

internal = old.internal
b, digest = pairs.b, pairs.digest
PRIOR = "01b2bb917e16f38b9e61626fd4dd1bd429d1335457250a71c397f948c03a66a0"


def combine(base, signal, keep, ignore):
    signal = np.asarray(signal).reshape(base.shape)
    assert np.isfinite(signal).all() and np.abs(signal).max() <= 1
    alpha = internal.direct.fit.discount(
        torch.as_tensor(base), torch.as_tensor(signal, dtype=torch.float64)
    ).numpy()
    assert np.all((alpha >= 0) & (alpha <= 1))
    return (keep + alpha * (ignore - keep)).clip(0, 1), alpha


def controls():
    data, p, w, original, r, y, phase, key = pairs.inputs()
    assert key == PRIOR
    base = w["conditional"]
    for k, a in original.items():
        name = "return_" + k
        p[name], w[name] = old.apply(p["apply"], p["ignore"], a, r["calibrated"])
    np.testing.assert_allclose(
        p["return_bilinear"], p["calibrated"], rtol=0, atol=1e-12
    )
    direct = b.fresh.read(internal.direct.PATH)
    assert digest(direct) == pairs.prior.study.BILINEAR
    for k, v in direct["outputs"].items():
        name = "episode_" + k
        p[name], w[name] = combine(base, v["signal"], p["apply"], p["ignore"])
    return data, p, w, r, y, phase


def report(folder):
    data, p, w, r, y, phase = controls()
    checks = internal.report(folder)
    models = {}
    for model, ref in checks["models"].items():
        path = folder / f"r1007-{model}.json.gz"
        assert ref["sha256"] == b.decoder.sha256_file(path)
        signals, _ = internal.verify(model, b.fresh.read(path))
        raw, a = internal.direct.predict(data["held"]["x"], signals["residual"])
        restored, u = old.apply(p["apply"], p["ignore"], a, r["calibrated"])

        def read(k, source=signals):
            return combine(w["conditional"], source[k], p["apply"], p["ignore"])

        forecast, alpha = read("residual")
        errors = {}
        for k in ("removed", "currentOnly", "retracted", "restored"):
            target = forecast if k == "restored" else p["conditional"]
            errors[k] = float(np.abs(read(k)[0] - target).max())
        valid = ref["valid"] and max(errors.values()) <= 1e-6
        row = old.score.evaluate(
            p | {"raw": raw, "return_internal": restored, model: forecast},
            w | {"raw": a, "return_internal": u, model: alpha},
            y,
            phase,
            model,
        )
        assert abs(row["brier"]["raw"] - ref["brier"][model]) < 1e-12
        models[model] = row | {
            "valid": valid,
            "checks": errors,
            "sha256": ref["sha256"],
            "pass": valid and row["pass"],
        }
    return {
        "run": 1028,
        "source": PRIOR,
        "original": digest(checks),
        "models": models,
        "newTargets": 0,
        "heldTargets": 8192,
        "pass": all(r["pass"] for r in models.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    b.decoder.print_report(report(parser.parse_args().folder))

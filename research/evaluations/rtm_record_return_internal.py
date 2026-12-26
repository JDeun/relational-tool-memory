"""R1019. Share the calibrated return factor across all frozen-LM and direct policies."""

import argparse
from pathlib import Path

import numpy as np
import rtm_record_pair_internal as internal
import rtm_record_return_limit as limit
import torch

b, root, score = limit.b, limit.root, limit.cal.score


def apply(keep, ignore, amount, returned):
    alpha = amount * (1 - returned)
    assert np.isfinite(alpha).all() and alpha.min() >= 0 and alpha.max() <= 1
    return (keep + alpha * (ignore - keep)).clip(0, 1), alpha


def report(folder):
    data, p, w, original, r, y, phase, previous = limit.inputs()
    checks = internal.report(folder)
    for k, weight in original.items():
        name = "adjusted_" + k
        p[name], w[name] = apply(p["apply"], p["ignore"], weight, r["calibrated"])
    np.testing.assert_allclose(
        p["adjusted_bilinear"], p["calibrated"], rtol=0, atol=1e-12
    )
    models = {}
    for model, ref in checks["models"].items():
        path = folder / f"r1007-{model}.json.gz"
        assert ref["sha256"] == b.decoder.sha256_file(path)
        signals, _ = internal.verify(model, b.fresh.read(path))
        raw, a = internal.direct.predict(data["held"]["x"], signals["residual"])
        _, zero = internal.direct.predict(data["held"]["x"], signals["removed"])
        np.testing.assert_allclose(zero, original["soft"], rtol=0, atol=1e-6)
        pred, amount = apply(p["apply"], p["ignore"], a, r["calibrated"])
        row = score.evaluate(
            p | {"raw": raw, model: pred},
            w | {"raw": a, model: amount},
            y,
            phase,
            model,
        )
        assert abs(row["brier"]["raw"] - ref["brier"][model]) <= 1e-12
        models[model] = row | {
            "sha256": ref["sha256"],
            "valid": ref["valid"],
            "pass": row["pass"] and ref["valid"],
        }
    return {
        "run": 1019,
        "heldTargets": 8192,
        "newTargets": 0,
        "source": previous["forecasts"],
        "original": limit.digest(checks),
        "models": models,
        "pass": all(v["pass"] for v in models.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    torch.set_num_threads(1)
    b.decoder.print_report(report(parser.parse_args().folder))

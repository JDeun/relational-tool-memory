"""R1006. Score paired record discount against removal, use, and learned rivals."""

import numpy as np
import rtm_record_pair_direct as direct
import torch

b, trial, digest = direct.b, direct.trial, direct.digest
score = trial.score


def evaluate(predictions, weights, y, phase, primary):
    assert all(
        p.shape == y.shape == phase.shape == (2, 4, 8, 2, 64)
        and np.isfinite(p).all()
        and 0 <= p.min() <= p.max() <= 1
        for p in predictions.values()
    )
    losses = {k: (v - y) ** 2 for k, v in predictions.items()}
    indices = (
        np.arange(2)[None, :, None, None],
        np.arange(4)[None, None, :, None],
        np.random.default_rng(94901).integers(8, size=(50000, 2, 4, 8)),
    )

    def compare(k):
        return score.contrasts(losses[k] - losses[primary], phase, indices)

    refs = {k: compare(k) for k in losses if k != primary}
    by = refs["apply"]
    ok = (
        all(
            score.uniform(r["all"]) and r["all"]["gain"] >= 0.0005
            for r in refs.values()
        )
        and by["rule"]["bounds"][0] > 0
        and all(by[k]["gain"] >= 0 for k in ("fault", "ruleReturn", "faultReturn"))
    )
    return {
        "primary": primary,
        "pass": ok,
        "vs": refs,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "discount": {
            k: [float(w[phase == i].mean()) for i in range(5)]
            for k, w in weights.items()
        },
        "phases": ["before", "rule", "fault", "ruleReturn", "faultReturn"],
    }


def inputs():
    data = direct.read()
    row = b.fresh.read(direct.PATH)
    assert row == direct.controls(data)
    key, (pair, phase, y, reference) = direct.data.task.model.prior.load_data()
    assert key == data["evaluation"]
    held = np.asarray(data["held"]["x"])
    np.testing.assert_array_equal(direct.data.encode(np.moveaxis(pair, 0, -3)), held)
    off, on, q, soft, _ = np.moveaxis(reference, -2, 0)
    zero = np.zeros_like(q)
    p, w = direct.predict(held, zero)
    np.testing.assert_allclose(p, soft, rtol=0, atol=1e-10)
    np.testing.assert_allclose(w, q, rtol=0, atol=1e-10)
    forecasts = {"apply": on, "ignore": off, "soft": p}
    weights = {"soft": w}
    for k, result in row["outputs"].items():
        forecasts[k] = np.array(result["predictions"])
        weights[k] = np.array(result["discount"])
    return data, digest(row), forecasts, weights, y, phase


def report():
    data, key, forecasts, weights, y, phase = inputs()
    return {
        "run": 1006,
        "input": digest(data),
        "forecasts": key,
        "heldTargets": 8192,
        "newTargets": 0,
        **evaluate(forecasts, weights, y, phase, "bilinear"),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

"""R875. Transfer, temper or ignore old calibration after a quality switch."""

import numpy as np
import rtm_pair_finite as trial
import torch

RATES = (0.0, 0.1, 0.25, 0.5, 1.0)


def switch(table, p):
    assert 0 <= p <= 1
    return (1 - p) * table + p * table[::-1]


def crossing(left, right):
    a, b = (left - right).mean((1, 2))
    assert abs(a - b) > 1e-12
    point = a / (a - b)
    np.testing.assert_allclose((1 - point) * a + point * b, 0, atol=1e-12, rtol=0)
    return float(point)


def assess(pairs, y, novel):
    old = trial.calibration(64, trial.rates("verified"))
    results = {}
    for name, p in (("keep", 0.0), ("temper", 0.25), ("ignore", 0.5)):
        assumed = switch(old, p)

        def risk(actual, assumed=assumed):
            return trial.risks(pairs, y, switch(old, actual), assumed=assumed).mean(0)

        results[name] = np.stack([risk(0), risk(1)])
        np.testing.assert_allclose(risk(0.25), 0.75 * results[name][0] + 0.25 * results[name][1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(results["ignore"][0], results["ignore"][1], rtol=0, atol=1e-12)
    cuts = {k: crossing(results[k], results["ignore"]) for k in ("keep", "temper")}
    cuts["keepVsTemper"] = crossing(results["keep"], results["temper"])
    rows = {}
    for rate in RATES:
        loss = {k: (1 - rate) * a + rate * b for k, (a, b) in results.items()}
        gains = {}
        for k in ("keep", "ignore"):
            d = loss[k] - loss["temper"]
            gains[k] = {
                "mean": float(d.mean()),
                "bounds": trial.repeated.pair.audit.bootstrap(d.reshape(4, 4, 8).mean(-1)),
                "novel": float(d[novel].mean()),
            }
        rows[str(rate)] = {"brier": {k: float(v.mean()) for k, v in loss.items()}, "gains": gains}
    return {
        "crossings": cuts,
        "rows": rows,
        "pass": all(v["mean"] > 0 and v["bounds"][0] > 0 for v in rows["0.25"]["gains"].values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    panels = {k: assess(*args) for k, args in zip(("827", "848"), trial.repeated.panels(), strict=True)}
    trial.repeated.signed.b.decoder.print_report(
        {
            "run": 875,
            "heldTargets": 2048,
            "newTargets": 0,
            "simulated": True,
            "panels": panels,
            "pass": all(v["pass"] for v in panels.values()),
        }
    )

"""R1084. Pointwise binary-target ceiling for changing only suspect odds."""

import json

import numpy as np
import rtm_age_confirm_transfer_score as score
import torch

direct = score.direct
CAPS = (0, 0.001, 0.01, 0.1, 0.5, 1)


def envelope(z, y, mask, cap):
    assert z.shape == (len(y), 4) and mask.shape == y.shape
    assert np.isin(y, [0, 1]).all() and 0 <= cap <= 1
    u, v, a, c = z.T
    assert (z >= 0).all() and (a + c > 0).all() and (u <= a).all() and (v <= c).all()

    def loss(s):
        t = np.exp(16 * s)
        return ((u + t * v) / (a + t * c) - y) ** 2

    plus = loss(cap * mask)
    minus = loss(-cap * mask)
    base = loss(0)
    return {
        "both": np.minimum(plus, minus),
        "weaken": np.minimum(plus, base),
        "strengthen": np.minimum(minus, base),
    }


def report():
    inputs, held, controls = score.controls()
    results = {}
    for condition, rows, ref, number in (
        ("original", inputs, "reassess", 1074),
        ("confirmed", held, "both", 1082),
    ):
        saved = json.loads(
            (score.root / f"rtm-autoresearch-{number}-direct.json").read_bytes()
        )
        assert saved["forecasts"] == (
            score.earlier.LOCK if number == 1074 else score.DIRECT
        )
        panels = saved if number == 1074 else saved["panels"]
        z = direct.fit.masses(torch.tensor(rows, dtype=torch.float64)).numpy()
        _, delta, _ = direct.fit.inputs(rows, "cpu")
        active = delta.any(1).numpy()
        results[condition] = {}
        for k, (all_losses, y, phase, _) in controls.items():
            history = panels[k]["brier"]
            assert history == {n: float(all_losses[n].mean()) for n in history}
            best = min(history, key=history.get)
            sl = slice(8192) if k == "pairs" else slice(8192, None)
            target = y.ravel()
            part = {}
            for cap in CAPS:
                bound = envelope(z[sl], target, active[sl], cap)
                if cap == 0:
                    np.testing.assert_allclose(
                        bound["both"], all_losses[ref].ravel(), rtol=0, atol=1e-10
                    )
                for sign, key in ((1, "weaken"), (-1, "strengthen")):
                    arm = direct.predict(rows, sign * cap * active)[k]
                    np.testing.assert_allclose(
                        np.minimum((arm - y) ** 2, all_losses[ref]).ravel(),
                        bound[key],
                        atol=1e-10,
                        rtol=0,
                    )
                part[str(cap)] = {
                    key: {
                        "loss": float(v.mean()),
                        "gainVsBest": history[best] - float(v.mean()),
                        "gainVsOff": history[ref] - float(v.mean()),
                        "excluded": history[best] - float(v.mean()) < 0.0005,
                        "phaseVsOff": [
                            float(
                                (all_losses[ref] - v.reshape(y.shape))[
                                    phase == i
                                ].mean()
                            )
                            for i in range(5)
                        ],
                    }
                    for key, v in bound.items()
                }
            for key in ("both", "weaken", "strengthen"):
                assert np.all(np.diff([v[key]["loss"] for v in part.values()]) <= 1e-12)
            results[condition][k] = {
                "best": best,
                "off": ref,
                "writable": int(active[sl].sum()),
                "ceilings": part,
            }
    return {
        "run": 1084,
        "heldTargets": 12288,
        "newTargets": 0,
        "original": score.trial.source.LOCK,
        "confirmed": score.INPUTS,
        "panels": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    score.b.decoder.print_report(report())

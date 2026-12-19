"""R1096. Information value of an imperfect inspection-fault signal, no retraining."""

import json

import numpy as np
import rtm_age_fault_teacher_score as prior
import torch

score, b, study = prior.score, prior.b, prior.study
RATES = (0, 0.01, 0.05, 0.1, 0.25, 0.5)


def sensor(z, truth, error):
    assert 0 <= error <= 0.5 and truth.dtype == bool and z.shape == truth.shape + (4,)
    u, v, a, c = np.moveaxis(z, -1, 0)
    np.testing.assert_allclose(a + c, 1, rtol=0, atol=1e-12)
    base = (u + v) / (a + c)
    predictions = []
    probabilities = []
    unsupported = 0
    for answer in (0, 1):
        l0, l1 = (error, 1 - error) if answer else (1 - error, error)
        mass = a * l0 + c * l1
        p = np.divide(u * l0 + v * l1, mass, out=base.copy(), where=mass > 0)
        prob = np.where(truth == answer, 1 - error, error)
        unsupported += int(((prob > 0) & (mass == 0)).sum())
        assert p.min() >= 0 and p.max() <= 1
        predictions.append(p)
        probabilities.append(prob)
    return np.stack(predictions), np.stack(probabilities), unsupported


def contrast(delta, paired):
    r = score.trial.audited.inference.compare(delta, paired)
    r["pass"] = bool(
        r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
    )
    return r


def report():
    old = b.fresh.read(study.PATH)
    latest = b.fresh.read(prior.teacher.PATH)
    assert study.digest(old) == prior.prior.LOCK and study.digest(latest) == prior.LOCK
    stable = json.loads((study.root / "rtm-autoresearch-1095-direct.json").read_bytes())
    assert stable["forecasts"] == prior.LOCK
    plain, verified, inputs = score.controls()
    panels = {}
    for cond, x, off in (
        ("original", plain, "reassess"),
        ("confirmed", verified, "both"),
    ):
        rows = study.encode(x)
        assert study.digest(rows) == latest["held"][cond]
        z = study.direct.fit.masses(torch.tensor(rows, dtype=torch.float64)).numpy()
        panels[cond] = {}
        for name, (controls, y, phase, _) in inputs.items():
            paired = name == "pairs"
            saved = stable["panels"][cond][name]["brier"]
            losses = {n: controls[n] for n in saved if n in controls}
            for doc in (old, latest):
                losses.update(
                    {
                        n: (np.array(row[cond][name]) - y) ** 2
                        for n, row in doc["outputs"].items()
                    }
                )
            assert saved == {n: float(v.mean()) for n, v in losses.items()}
            best = min(saved, key=saved.get)
            values = (z[:8192] if paired else z[8192:]).reshape(*y.shape, 4)
            rates = {}
            for error in RATES:
                pred, mass, count = sensor(values, phase == 2, error)
                loss = ((pred - y) ** 2 * mass).sum(0)
                if error == 0.5:
                    np.testing.assert_allclose(loss, losses[off], atol=1e-10, rtol=0)
                d = losses[off] - loss
                rates[str(error)] = {
                    "unsupported": count,
                    "brier": float(loss.mean()),
                    "vsOff": contrast(d, paired),
                    "vsBest": contrast(losses[best] - loss, paired),
                    "phaseVsOff": [float(d[phase == i].mean()) for i in range(5)],
                }
            panels[cond][name] = {"best": best, "off": off, "rates": rates}
    return {
        "run": 1096,
        "heldTargets": 12288,
        "newTargets": 0,
        "controls": prior.LOCK,
        "diagnosticOnly": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

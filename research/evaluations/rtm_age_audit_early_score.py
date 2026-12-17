"""R1077. Keep pre-audit losses and compare immediate with delayed verification."""

import json

import numpy as np
import rtm_age_audit_early as early
import torch

trial, old = early.trial, early.old
LOCK = "a1c99ed348454d1c1a87ff70478d3f7aac09b91e40c45c99160a5c2707d9d8a7"


def repair(dirty, clean, hit, t):
    assert t.shape == hit.shape == dirty.shape[:-1]
    prob = (np.arange(dirty.shape[-1]) >= t[..., None]) * hit[..., None]
    v = dirty * (1 - prob) + clean[:, None, :] * prob
    np.testing.assert_array_equal(v[prob == 0], dirty[prob == 0])
    return v.mean(1)


def report():
    saved = trial.b.fresh.read(trial.full.PATH)
    doc = trial.b.fresh.read(trial.PATH)
    choices = trial.b.fresh.read(early.PATH)
    original = json.loads(
        (trial.root / "rtm-autoresearch-1076-audit.json").read_bytes()
    )
    assert trial.digest(saved) == doc["source"] == trial.full.LOCK
    assert (
        trial.digest(choices) == LOCK
        and choices["source"] == trial.digest(doc) == old.LOCK == original["forecasts"]
    )
    rows = doc["entries"]
    times = np.array([r["steps"] for r in rows])
    late = np.broadcast_to(times[:, 3:], times.shape)
    chosen = np.array(choices["choices"])
    actual = np.take_along_axis(times, chosen, axis=1)
    hit = (chosen == np.arange(4)).astype(float)
    assert times.shape == hit.shape == (192, 4)
    assert (actual <= late).all()
    plan = {
        key: (
            np.diagonal(
                np.array([r["decisions"][key] for r in rows]), axis1=1, axis2=2
            ),
            late,
        )
        for key in rows[0]["decisions"]
    }
    plan.update(
        {
            "known": (np.ones_like(hit), late),
            "none": (np.zeros_like(hit), late),
            "immediate": (hit, actual),
            "delay": (hit, late),
            "randomArrival": (np.full_like(hit, 0.25), times),
        }
    )
    ref = np.array(saved["forecasts"]["reassess"])
    broken = np.array([r["damaged"] for r in rows])
    panels = {}
    for k, (_, y, phase) in trial.full.score.controls().items():
        paired = k == "pairs"
        sl = slice(128) if paired else slice(128, None)
        target = (
            y.transpose(0, 3, 1, 2, 4).reshape(128, 64) if paired else y.reshape(64, 64)
        )
        clean = (ref[sl] - target) ** 2
        dirty = (broken[sl] - target[:, None]) ** 2
        np.testing.assert_allclose(
            repair(dirty, clean, np.ones_like(hit[sl]), times[sl]),
            clean,
            atol=1e-12,
            rtol=0,
        )
        scores = {}
        for name, (prob, t) in plan.items():
            v = repair(dirty, clean, prob[sl], t[sl])
            scores[name] = (
                v.reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
                if paired
                else v.reshape(4, 2, 8, 64)
            )
        losses = {name: float(v.mean()) for name, v in scores.items()}
        for name, val in original["panels"][k]["brier"].items():
            assert abs(losses[name] - val) < 1e-12
        comparisons = {}
        for name, v in scores.items():
            if name == "immediate":
                continue
            d = old.inference.compare(v - scores["immediate"], paired)
            d["pass"] = bool(
                d["gain"] >= 0.0005 and d["bounds"][0] > 0 and min(d["families"]) >= 0
            )
            comparisons[name] = d
        panels[k] = {
            "brier": losses,
            "vs": comparisons,
            "hit": float(hit[sl].mean()),
            "meanStepsEarlier": float((late[sl] - actual[sl]).mean()),
            "phaseVsDelay": [
                float((scores["delay"] - scores["immediate"])[phase == i].mean())
                for i in range(5)
            ],
            "pass": all(
                comparisons[n]["pass"] for n in ("posterior", "delay", "randomArrival")
            ),
        }
    return {
        "run": 1077,
        "newTargets": 0,
        "heldTargets": 12288,
        "forecasts": LOCK,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())

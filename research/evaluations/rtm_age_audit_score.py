"""R1076. Average each randomized decision's loss before resampling environments."""

import numpy as np
import rtm_age_audit as trial
import rtm_age_interactions as inference
import rtm_age_reassess_score as base
import torch

LOCK = "a3e6b0486427baf44bd19c3483d4ffaf8c15a79ec7c248be65342111723abbaa"


def mix_loss(damaged, clean, hit, eligible):
    assert np.all((0 <= hit) & (hit <= 1))
    prob = hit[..., None] * eligible[:, None, :]
    return ((1 - prob) * damaged + prob * clean[:, None, :]).mean(1)


def report():
    doc = trial.b.fresh.read(trial.PATH)
    saved = trial.b.fresh.read(trial.full.PATH)
    assert (
        trial.digest(doc) == LOCK
        and doc["source"] == trial.digest(saved) == trial.full.LOCK
    )
    rows = doc["entries"]
    times = np.array([r["time"] for r in rows])
    np.testing.assert_array_equal(times, np.asarray(saved["steps"])[:, 3])
    gap = max(r["gap"] for r in rows)
    assert gap <= 1e-10
    ref = np.array(saved["forecasts"]["reassess"])
    broken = np.array([r["damaged"] for r in rows])
    assert ref.shape == (192, 64) and broken.shape == (192, 4, 64)
    hits = {}
    for key in rows[0]["decisions"]:
        p = np.asarray([r["decisions"][key] for r in rows])
        assert p.shape == (192, 4, 4) and p.min() >= 0
        np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12, rtol=0)
        hits[key] = np.diagonal(p, axis1=1, axis2=2)
    np.testing.assert_array_equal(hits["uniform"], 0.25)
    hits.update({"known": np.ones((192, 4)), "none": np.zeros((192, 4))})
    eligible = np.arange(64) >= times[:, None]
    panels = {}
    for name, (_, y, phase) in trial.full.score.controls().items():
        paired = name == "pairs"
        sl = slice(128) if paired else slice(128, None)
        truth = (
            y.transpose(0, 3, 1, 2, 4).reshape(128, 64) if paired else y.reshape(64, 64)
        )
        dirty = (broken[sl] - truth[:, None, :]) ** 2
        clean = (ref[sl] - truth) ** 2
        scores = {}
        for k, h in hits.items():
            loss = mix_loss(dirty, clean, h[sl], eligible[sl])
            np.testing.assert_array_equal(
                loss[~eligible[sl]], dirty.mean(1)[~eligible[sl]]
            )
            scores[k] = (
                loss.reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
                if paired
                else loss.reshape(4, 2, 8, 64)
            )
        np.testing.assert_allclose(
            (base.shape(ref, name) - y) ** 2,
            clean.reshape(2, 2, 4, 8, 64).transpose(0, 2, 3, 1, 4)
            if paired
            else clean.reshape(4, 2, 8, 64),
            atol=1e-12,
            rtol=0,
        )

        def check(a, c, paired=paired):
            result = inference.compare(a - c, paired)
            result["pass"] = bool(
                result["gain"] >= 0.0005
                and result["bounds"][0] > 0
                and min(result["families"]) >= 0
            )
            return result

        comparisons = {
            k: check(v, scores["posterior"])
            for k, v in scores.items()
            if k != "posterior"
        }
        hit = {k: float(v[sl].mean()) for k, v in hits.items()}
        panels[name] = {
            "hit": hit,
            "clean": float(clean.mean()),
            "brier": {k: float(v.mean()) for k, v in scores.items()},
            "vs": comparisons,
            "gainVsNoRepair": {
                k: float((scores["none"] - v).mean()) for k, v in scores.items()
            },
            "phaseVsNone": [
                float((scores["none"] - scores["posterior"])[phase == i].mean())
                for i in range(5)
            ],
            "pass": hit["posterior"] > 0.25
            and all(comparisons[k]["pass"] for k in ("uniform", "disagreement")),
        }
    return {
        "run": 1076,
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "maxRestoreGap": gap,
        "panels": panels,
        "pass": all(v["pass"] for v in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    trial.b.decoder.print_report(report())

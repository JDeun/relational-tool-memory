"""R1099. Same-cost policy comparisons and separate one-check references."""

import numpy as np
import rtm_age_fault_two as replay
import torch

b, old, trial = replay.b, replay.trial.prev, replay.trial
LOCK = "e8e07070bd98597a6ee8ccc5a2a6a7fd82eaac1d2dda4da65e38e715d7552e03"


def report():
    doc = b.fresh.read(replay.PATH)
    assert replay.digest(doc) == LOCK
    single = b.fresh.read(replay.study.PATH)
    assert replay.digest(single) == replay.previous.LOCK == doc["source"]
    earlier = b.fresh.read(trial.study.PATH)
    assert replay.digest(earlier) == trial.audited.LOCK
    rows = doc["entries"]
    values = np.array([r["outputs"] for r in rows])
    assert values.shape == (192, 6, 64)
    policies = {
        n: np.asarray([r["choices"][n] for r in rows]) for n in rows[0]["choices"]
    }
    first = np.array([r["first"] for r in rows])
    references = {
        "oneSameStart": np.array(single["outputs"])[np.arange(192), first],
        "oneImmediate": np.array(earlier["predictions"]["both"]),
    }
    out = {}
    for name, (_, y, _) in trial.study.full.score.controls().items():
        paired = name == "pairs"
        sl = slice(128) if paired else slice(128, None)

        def loss(p, k=name, truth=y):
            return (old.base.shape(p, k) - truth) ** 2

        arms = {n: loss(values[np.arange(192), v]) for n, v in policies.items()}
        fixed = {
            f"fixed{i + 1}{j + 1}": loss(values[:, pos])
            for pos, (i, j) in enumerate(replay.PAIRS)
        }
        arms.update(fixed)
        matrix = np.stack(list(fixed.values()))
        arms["uniform"] = matrix.mean(0)
        lower = float(matrix.mean(-1).min(0).mean())
        ours = arms["adaptive"]

        def compare(v, actual=ours, is_pairs=paired):
            r = trial.audited.inference.compare(v - actual, is_pairs)
            r["pass"] = bool(
                r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) >= 0
            )
            return r

        vs = {k: compare(v) for k, v in arms.items() if k != "adaptive"}
        refs = {k: compare(loss(v)) for k, v in references.items()}
        baseline = min(float(v.mean()) for v in arms.values())
        out[name] = {
            "vs": vs,
            "oneCheck": refs,
            "brier": {k: float(v.mean()) for k, v in arms.items()},
            "upperVsBest": baseline - lower,
            "upperVsAdaptive": float(ours.mean()) - lower,
            "differentAgreement": sum(r["reversal"] for r in rows[sl]),
            "differentDecisions": int(
                (policies["next"][sl] != policies["conflict"][sl]).sum()
            ),
            "adaptiveActions": np.bincount(
                policies["adaptive"][sl], minlength=6
            ).tolist(),
            "pass": all(r["pass"] for r in vs.values()),
        }
    return {
        "run": 1099,
        "forecasts": LOCK,
        "heldTargets": 12288,
        "newTargets": 0,
        "panels": out,
        "pass": all(v["pass"] for v in out.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

"""R1909. Best single choice with per-history, prefix, full or per-step hindsight."""

import json

import numpy as np
import rtm_carry_delivery_review_score as trial
import torch

LOCK = "bbe9a16306cf87f3cec133db27d439017d3475421fad7cc69fd63466462fd942"


def best(loss, q):
    assert loss.shape[:2] == (4, 256) and q.shape == (256,)
    cost = loss * q[None, :, None]
    path = cost.sum(-1)
    result = {
        "history": path.sum(1).min(),
        "prefix": path.reshape(4, 16, 16).sum(1).min(0).sum(),
        "full": path.min(0).sum(),
        "step": cost.min(0).sum(),
    }
    assert (np.diff(list(result.values())) <= 1e-12).all()
    return result


def report():
    doc, base = trial.load(LOCK)
    q = trial.trial.scenarios()[-1]
    y = trial.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    count = 64 - base["steps"][:, 3]
    rows = []
    for j, c in enumerate(count):
        p, _, choice, _ = trial.actions(doc, base, j)
        loss = (p[:, :, -c:] - y[j, -c:]) ** 2
        options = loss[3:7]
        np.testing.assert_array_equal(options[choice[0], np.arange(256)], loss[0])
        row = best(options, q)
        row["impact"] = q @ loss[0].sum(1)
        row["latest"] = q @ options[-1].sum(1)
        assert (
            row["prefix"] <= row["impact"] + 1e-12
            and row["history"] <= row["latest"] + 1e-12
        )
        rows.append(row)

    def summarize(v):
        return {
            "all": float(v.sum() / count.sum()),
            "panels": (
                v.reshape(3, 128).sum(1) / count.reshape(3, 128).sum(1)
            ).tolist(),
        }

    risk = {k: np.asarray([v[k] for v in rows]) for k in rows[0]}
    assert count.sum() == 10167
    result = {
        base: {
            k: summarize(risk[base] - risk[k])
            for k in ("history", "prefix", "full", "step")
        }
        for base in ("impact", "latest")
    }
    return {
        "run": 1909,
        "source": LOCK,
        "newTargets": 0,
        "hindsight": True,
        "development": True,
        "requests": int(count.sum()),
        "results": result,
        "predictionMet": min(result["impact"]["prefix"]["panels"]) >= 0.0005,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

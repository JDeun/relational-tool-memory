"""R1914. Limit attainable gain to switches among existing learned choices."""

import json

import numpy as np
import rtm_carry_delivery_policy_score as study
import torch

LOCK = "34b9b7665cf1c792607b1e5231ad9fbab3f8ad822f3521eedd95032c051cb0dd"
review = study.review


def bounds(loss, q):
    assert loss.shape == (6, 256)
    paths = (loss * q).reshape(6, 16, 16).sum(1)
    return np.array([paths[0].sum() - paths[:n].min(0).sum() for n in (2, 6)])


def report():
    doc, base = study.load(LOCK)
    q = review.trial.scenarios()[-1]
    y = review.trial.prior.prev.source.direct.load()[3].reshape(384, 64)
    count = 64 - base["steps"][:, 3]
    rows = []
    for j, c in enumerate(count):
        out, _, _, _ = review.actions(doc, base, j)
        p = np.concatenate([out[:1], out[7:]])
        rows.append(bounds(((p[:, :, -c:] - y[j, -c:]) ** 2).sum(-1), q))
    gains = np.stack(rows)
    assert gains.min() >= -1e-12 and (gains[:, 0] <= gains[:, 1] + 1e-12).all()
    panels = gains.reshape(3, 128, 2).sum(1) / count.reshape(3, 128).sum(
        1, keepdims=True
    )
    result = {
        k: {
            "all": float(gains[:, i].sum() / count.sum()),
            "panels": panels[:, i].tolist(),
        }
        for i, k in enumerate(("pair", "six"))
    }
    return {
        "run": 1914,
        "source": LOCK,
        "development": True,
        "hindsight": True,
        "newTargets": 0,
        "results": result,
        "predictionMet": bool(panels[:, 1].min() < 0.0005),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

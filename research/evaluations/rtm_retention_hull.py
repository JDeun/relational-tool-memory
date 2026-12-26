"""R976. Upper bound on any constant convex ensemble of 13 forecasts."""

import numpy as np
import rtm_retention_task_score as task_score
import torch

task = task_score.task
trial, b, prior = task.trial, task.b, task.older.prior


def bound(x, y, steps=256):
    x = np.asarray(x).reshape(len(x), -1)
    y = np.asarray(y).ravel()
    assert x.shape[1:] == y.shape and np.isfinite(x).all()
    residual = x - y
    gram = (residual @ residual.T) / len(y)
    starts = np.eye(len(x))
    top = -np.inf
    ceiling = np.inf
    base = gram[0, 0]
    for row in starts:
        w = row.copy()
        for _ in range(steps):
            cross = gram @ w
            loss = w @ cross
            j = int(cross.argmin())
            slope = max(0.0, 2 * (loss - cross[j]))
            gain = base - loss
            ceiling = min(ceiling, gain + slope)
            if gain > top:
                top = gain
                best = w.copy()
            if slope < 1e-13:
                break
            denom = loss + gram[j, j] - 2 * cross[j]
            step = 1.0 if denom <= 0 else min(1.0, slope / (2 * denom))
            w += step * (starts[j] - w)
    observed = float(((x[0] - y) ** 2 - (best @ x - y) ** 2).mean())
    np.testing.assert_allclose(observed, top, atol=1e-12, rtol=0)
    assert best.min() >= -1e-14 and abs(best.sum() - 1) < 1e-12
    single = base - np.diag(gram).min()
    assert top >= single - 1e-12 and ceiling >= top - 1e-12
    upper = float(ceiling + 1e-12)
    return {
        "bestSingle": float(single),
        "attained": observed,
        "upper": upper,
        "weights": best.tolist(),
        "belowMargin": upper < 0.0005,
    }


def report():
    sources = [
        (prior.study.path, prior.DIGEST),
        (task.balanced.path, task.older.DIGEST),
        (task.path, task_score.DIGEST),
    ]
    _, joint, t, y, _, _ = prior.direct.load()
    key, (_, _, targets, ref) = prior.prior.load_data()
    base = joint[..., 1].sum(-1)
    transfer = [base]
    dev = [ref[..., 1, :]]
    labels = ["apply"]
    for path, digest in sources:
        doc = b.fresh.read(path)
        assert (
            trial.trial.digest(doc) == digest
            and doc["dev"] == key
            and doc["transfer"] == prior.direct.DIGEST
        )
        for k in prior.study.METHODS:
            record = doc["outputs"][k]
            labels.append(f"{doc['run']}/{k}")
            transfer.append(
                np.where(t[..., None], np.asarray(record["transfer"]), base)
            )
            dev.append(
                np.asarray(record["dev"])[..., 3]
                .reshape(2, 2, 4, 8, 64)
                .transpose(0, 2, 3, 1, 4)
            )
    assert len(labels) == len(set(labels)) == 13
    panels = {
        k: bound(np.asarray(transfer)[:, i], y[i])
        for i, k in enumerate(prior.direct.phases.IDS)
    }
    return {
        "run": 976,
        "newTargets": 0,
        "inputs": [d for _, d in sources],
        "methods": labels,
        "dev": bound(dev, targets),
        "panels": panels,
        "close": any(x["belowMargin"] for x in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

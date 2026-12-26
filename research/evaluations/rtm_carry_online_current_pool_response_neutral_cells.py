"""R3001–3007. Does record-level variation in a pre-evidence read matter?"""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_neutral as study
import torch

prev = study.prev
NAMES = prev.MODELS[:-1]
COLUMNS = ("actual", "zero", "mean", "cell")


def cells(x):
    # Prior to arrival the choice is masked. Columns 1, 2 are constant within a record.
    c = x[..., 0, 1:3]
    assert (x[..., 1:3] == c[..., None, :]).all()
    label = np.rint(c[..., 0] * 3 + 4 * c[..., 1]).astype(int)
    assert label.min() >= 0 and label.max() < 8
    return label


def fit(train, w):
    counts = np.zeros(8)
    sums = np.zeros((8, 6, 4))
    total = 0
    for label, z in train:
        total += label.shape[0] * label.shape[1]
        for j in range(8):
            d = (label == j) * w
            counts[j] += d.sum()
            sums[j] += np.einsum("hsp,hspmk->mk", d, z)
    assert abs(counts.sum() - total) < 1e-12
    mean = sums.sum(0) / total
    cell = np.divide(
        sums,
        counts[:, None, None],
        out=np.broadcast_to(mean, sums.shape).copy(),
        where=counts[:, None, None] > 0,
    )
    np.testing.assert_allclose(
        np.einsum("j,jmk->mk", counts, cell) / total, mean, rtol=0, atol=1e-12
    )
    return mean, cell, counts


def evaluate(row, features, weights, label, mean, cell):
    original, b, y, masks, steps, flips = row[0][1]
    before = original[:, :, :, :5]
    base = b[:, None, :, None]
    x, z, early, _, _ = features
    outputs = []
    checks = []
    for signal in (z, np.zeros_like(z), np.broadcast_to(mean, z.shape), cell[label]):
        u = study.decisions((x, signal, early, None, None), weights)[:, :, :, :5]
        after = before + u * (base - before)
        np.testing.assert_array_equal(
            np.where(early[:, :, :, None], before, after), before
        )
        outputs.append(after)
    p = np.stack(outputs, -2)
    for t in range(2):
        v = p[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append([count, err])
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (p - target) ** 2
    scores = np.einsum("hspmkt,p->hsmkt", gain, prev.old.W)
    return (np.einsum("hsmkt,lht->hslmk", scores, masks), masks.sum(-1)), checks


def materials():
    assert prev.fit.model.sha(prev.read.PATH) == prev.prev.skip.LOCK
    data = prev.load()
    with np.load(prev.read.PATH) as f:
        assert tuple(f["names"][:6]) == prev.MODELS
        archive = {k: f[k] for k in ("inputs", "index", "scores")}
    features = [
        study.prepare(n, i, data[i], archive) for i, n in enumerate(prev.TRIALS)
    ]
    return data, features


def report(lock):
    path = prev.ROOT / "rtm-autoresearch-3000-neutral.json"
    assert prev.fit.model.sha(path) == lock
    src = json.loads(path.read_text())
    data, features = materials()
    groups = [(cells(x), z) for x, z, *_ in features]
    scores = []
    fits = {}
    for i, n in enumerate(prev.TRIALS):
        ref = src["fits"][str(n)]
        train = [j for j in range(5) if j != i]
        assert [prev.TRIALS[j] for j in train] == ref["trained"]
        mean, cell, count = fit([groups[j] for j in train], prev.old.W)
        vals, checks = evaluate(
            data[i], features[i], ref["weights"], groups[i][0], mean, cell
        )
        fits[n] = {
            "mean": mean.tolist(),
            "cell": cell.tolist(),
            "count": count.tolist(),
            "checks": checks,
            "trained": ref["trained"],
        }
        scores.append(vals)
    rows = {}
    for key, ref, count, by, m in study.partial.aggregate(scores, src):
        prev_rows = np.array(ref["byTrial"])
        np.testing.assert_allclose(by[:, :, 0], prev_rows[:, :5, 1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(
            by[:, 0, 1], prev_rows[:, 5, 2] + prev_rows[:, 0, 3], atol=1e-13, rtol=0
        )
        rows[key] = {
            "counts": count.tolist(),
            "byTrial": by.tolist(),
            "means": dict(zip(NAMES, m.tolist(), strict=True)),
        }
    return {
        "run": 3007,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": NAMES,
        "fits": fits,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

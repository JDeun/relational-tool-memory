"""R3481–3488. Reassign every pair after removing one entire history."""

import json

import numpy as np
import rtm_carry_online_budget_split as prior
import torch

seal = prior.seal
SOURCE = seal.SEAL.with_name("rtm-autoresearch-3480-reliance-split.json")
SEEDS = (348801, 348802, 348803)


def reassign(error, coef):
    w = seal.joint.data.a.W
    dx = error[:, None, :, None] - error[None, :, None, :]
    choose = (dx > 0) + 0.5 * (dx == 0)
    np.einsum("iipq->ipq", choose)[:] = 0
    prob = ((choose @ w).sum(1) * w) / (len(error) - 1)
    assert abs(prob.sum() / len(error) - 0.5) < 1e-14
    return (coef * prob).sum((1, 2)) / len(error)


def optimum(z):
    a, b = z[..., 0], z[..., 1]
    assert np.min(a) > 0
    return (b / (2 * a)).clip(0, 1)


def margin(z):
    return 0.96 * z[..., 0] - 0.8 * z[..., 1]


def measure(e, p, q, w, y, seed, ref):
    pseudo = []
    errors = []
    for t in range(2):
        delta = q[t] - p[t]
        raw = np.stack([delta**2, 2 * delta * (y[:, None] - p[t])]).mean(-1)
        blocks = []
        for i in range(0, 256, 32):
            s = slice(i, i + 32)
            panel = e[t, s]
            coef = raw[:, s]
            z = prior.audit.pairs(panel, coef)
            main = z.mean(0)
            other = seal.joint.group(panel, coef, w[t, s]).T
            errors.append(float(abs(z - other).max()))
            for k in range(32):
                keep = np.arange(32) != k
                alt = reassign(panel[keep], coef[:, keep])
                errors.append(float(abs(alt - (32 * main - z[k]) / 31).max()))
            blocks.append(z)
        pseudo.append(np.stack(blocks))
    vals = np.mean(pseudo, axis=0)
    point = vals.mean((0, 1))
    original = margin(point)
    errors.append(float(abs(float(optimum(point)) - ref["commonOptimum"]) * point[0]))
    errors.append(float(abs(original - (ref["common20"] - ref["full"]))))
    assert max(errors) < 1e-15
    reduced = (point + (vals.mean(1, keepdims=True) - vals) / (8 * 31)).reshape(-1, 2)
    assert reduced.shape == (256, 2)
    best = optimum(reduced)
    diff = margin(reduced)
    counts = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (20000, 8))
    samples = counts.reshape(20000, -1) @ vals.reshape(-1, 2) / 256

    def bounds(x):
        return np.quantile(x, [0.025, 0.975]).tolist()

    return {
        "seed": seed,
        "optimum": float(optimum(point)),
        "margin": float(original),
        "range": [float(best.min()), float(best.max())],
        "changed": np.where(np.sign(diff) != np.sign(original))[0].tolist(),
        "quantileOptimum": bounds(optimum(samples)),
        "quantileMargin": bounds(margin(samples)),
        "deleted": reduced.tolist(),
        "maxError": max(errors),
    }


def report():
    assert (
        seal.sha(SOURCE)
        == "10cc135ab480c29ee09f3a5456511a850fba85185f5977f0b42d55f162127b39"
    )
    ref = json.loads(SOURCE.read_text())["runs"]
    old = prior.cause.fit.request.inputs()[-2:, ..., 0]
    with np.load(prior.reader.PATH) as f:
        err = np.concatenate([old, f["grid"][None, ..., 5, 0]])
    assert err.shape == (3, 2, 256, 9)
    runs = {}
    for seed, e, (n, p, q, w, y, _, _, _, rows) in zip(
        SEEDS, err, prior.panels(), strict=True
    ):
        overall = {
            k: np.mean([v[k] for key, v in rows.items() if key.endswith("/all")])
            for k in ("full", "common20")
        }
        runs[n] = measure(e, p, q, w, y, seed, {**ref[str(n)], **overall})
    return {"run": 3488, "source": seal.sha(SOURCE), "draws": 20000, "runs": runs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))

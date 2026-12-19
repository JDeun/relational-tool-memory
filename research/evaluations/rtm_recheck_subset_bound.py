"""R929. Certify the attainable Brier gain after the second scheduled recheck."""

from itertools import combinations

import numpy as np
import rtm_recheck_subset_score as subset
import torch

b = subset.b


def certify(paths, y):
    assert paths.shape == (4, len(y)) and len(y) > 0 and np.isin(y, [0, 1]).all()
    # Center the convex hull at the target, then project the origin onto its faces.
    r = paths - y
    discrete = float(np.min((r * r).sum(-1)))
    instant = float((r * r).min(0).sum())
    best = np.inf
    for n in range(1, 5):
        for ids in combinations(range(4), n):
            f = r[list(ids)]
            w = np.ones(n)
            if n > 1:
                w[1:] = np.linalg.lstsq((f[1:] - f[0]).T, -f[0], rcond=1e-12)[0]
                w[0] = 1 - w[1:].sum()
                if w.min() < -1e-10:
                    continue
                w = w.clip(0)
                w /= w.sum()
            residual = w @ f
            loss = float(residual @ residual)
            if loss < best:
                best = loss
                weights = np.zeros(4)
                weights[list(ids)] = w
    z = weights @ r
    gap = max(0.0, float(-2 * ((r - z) @ z).min()))
    assert gap <= 1e-9 and abs(z @ z - best) <= 1e-10
    assert instant <= best + 1e-10 and best <= discrete + 1e-10
    base = float(r[-1] @ r[-1])
    return np.array([base - discrete, base - best + gap, base - instant]), weights, gap


def report():
    key, a, step, archive, drift = subset.load()
    _, y, _, _ = subset.robust.labels(archive)
    output = {}
    names = ("onePath", "fixedMixture", "perRequest")
    for i, k in enumerate(("827", "848", "886", "923")):
        rows = [
            certify(a[i, j, :, start:], y[i, j, start:])
            for j, start in enumerate(step[i, :, 1])
        ]
        gains, weights, gaps = map(np.array, zip(*rows, strict=True))
        count = 64 - step[i, :, 1]
        total = gains.sum(0)
        assert (np.diff(total) >= -1e-9).all()
        output[k] = {
            "exposed": int(count.sum()),
            "medianSteps": float(np.median(count)),
            "maxGap": float(gaps.max()),
            "full": dict(zip(names, (total / 8192).tolist(), strict=True)),
            "late": dict(zip(names, (total / count.sum()).tolist(), strict=True)),
            "weights": weights.tolist(),
        }
    return {
        "run": 929,
        "newTargets": 0,
        "heldTargets": 32768,
        "inputs": key,
        "maxDrift": drift,
        "panels": output,
        "excluded": {
            name: any(v["full"][name] < 0.0005 for v in output.values())
            for name in names
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

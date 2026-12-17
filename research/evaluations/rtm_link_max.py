"""R1198. Actual-target oracle versus label-free restoration under an audit cap."""

import json

import numpy as np
import rtm_link_allocation_score as prev
import torch

a, test = prev.study, prev.test


def maximum(values, prob):
    # Expectation of max(0, X_1,..., X_n) for independent categorical draws.
    assert values.shape[1] == len(prob) and np.isfinite(values).all()
    assert abs(prob.sum() - 1) < 1e-12 and prob.min() >= 0
    vals = np.maximum(values, 0)
    grid = np.unique(np.r_[0.0, vals.ravel()])
    cdf = np.ones(len(grid))
    for row in vals:
        mass = np.bincount(
            np.searchsorted(grid, row), weights=prob, minlength=len(grid)
        )
        cdf *= mass.cumsum()
    assert abs(cdf[-1] - 1) < 1e-11 and (np.diff(cdf) >= 0).all()
    return float(np.diff(grid) @ (1 - cdf[:-1]).clip(0, 1))


def bounds(values):
    return {
        "one": maximum(values, a.MASS),
        "four": float((np.maximum(values, 0) @ a.MASS).sum()),
        "forced": float((values @ a.MASS).sum()),
    }


def diagnostic(q, u, v, y):
    assert q.shape == u.shape == v.shape == y.shape == (4, 16)
    p = u + (v - u) * q
    diff = (q[:, a.swap.INDEX] - q[:, None]) * (v - u)[:, None]
    terms = diff**2 + 2 * diff * (p - y)[:, None]
    actual = terms.sum(-1) / 64
    np.testing.assert_allclose(
        actual,
        (((p[:, None] + diff - y[:, None]) ** 2 - (p - y)[:, None] ** 2).sum(-1)) / 64,
        rtol=0,
        atol=1e-15,
    )
    return {
        name + "_" + k: val
        for name, mat in (("task", actual), ("restore", (diff**2).sum(-1) / 64))
        for k, val in bounds(np.column_stack([np.zeros(4), mat])).items()
    }


def report():
    src = test.b.fresh.read(test.data.PATH)
    assert test.digest(src) == test.direct.SOURCE
    x = np.array(src["held"]["x"])[:, 32:]
    log = test.prior.log_change(x).reshape(192, 32)
    z = 2 * x.reshape(192, 32, 2, 4, 2)
    f = z[0, :, 0, 1:].sum((1, 2))
    u = z[:, :, 0, 0, 1] / (1 - f)
    v = z[:, :, 0, 1:, 1].sum(2) / f
    q = 1 / (1 + (1 - f) / f * np.exp(-log))
    clean = u + (v - u) * q
    np.testing.assert_allclose(clean, z[:, :, 1, :, 1].sum(2), rtol=0, atol=1e-12)
    old = json.loads((test.root / "rtm-autoresearch-1186-direct.json").read_bytes())
    data = prev.collect(None, old["direct"])
    y = prev.prev.labels()
    panels = {"pairs": [], "mixed": []}
    for meta, values in data:
        idx = np.array(meta["ids"])
        moment = values["codebook_value"]
        p, target = np.moveaxis(clean[idx], 2, 0), np.moveaxis(y[idx], 2, 0)
        mean, second = moment[:, :, 0], moment[:, :, 1]
        d = mean[:, 0] - mean[:, 3]
        task = ((second[:, 0] - second[:, 3]) - 2 * target * d).mean((1, 2))
        restored = ((second[:, 0] - second[:, 3]) - 2 * p * d).mean((1, 2))
        error = (2 * (p - target) * d).mean((1, 2))
        np.testing.assert_allclose(task, restored + error, rtol=0, atol=1e-14)
        results = []
        for i in range(32):
            s = diagnostic(q[idx, i], u[idx, i], v[idx, i], y[idx, i])
            assert (
                -1e-13 <= restored[i] <= s["restore_one"] + 1e-13
                and task[i] <= s["task_one"] + 1e-13
            )
            results.append(
                s
                | {
                    "direct": float(task[i]),
                    "directRestored": float(restored[i]),
                    "crossTerm": float(error[i]),
                }
            )
        panels["pairs" if idx.max() < 128 else "mixed"].append(
            {k: float(np.mean([z[k] for z in results])) for k in results[0]}
        )
    out = {}
    for k, rows in panels.items():
        assert len(rows) == 32
        expected = np.array(old[k]["methods"]["codebook_value"]["byOrder"])
        np.testing.assert_allclose(
            [v["direct"] for v in rows],
            expected[:, 0] - expected[:, 3],
            atol=1e-12,
            rtol=0,
        )
        avg = {m: float(np.mean([r[m] for r in rows])) for m in rows[0]}
        out[k] = {
            "byOrder": rows,
            "mean": avg,
            "taskRoom": avg["task_one"] - avg["direct"],
            "calibratedRoom": avg["restore_one"] - avg["directRestored"],
        }
    return {"run": 1198, "newTargets": 0, "source": old["direct"], **out}


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.b.decoder.print_report(report())

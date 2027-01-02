"""Post-hoc numerical sensitivity of the three original rolling predictors."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_qos_direct as d
import rtm_qos_score as score
from rtm_qos_examples import samples


def adjust(observed, mu, sd):
    ok = np.isfinite(observed) & (sd > 0)
    error = np.where(ok, observed - mu, 0.0)
    a = np.divide(error, sd, out=np.zeros_like(error), where=ok)
    b = error / np.clip(sd, 0.03, 2.0)
    c = np.clip(b, -4.0, 4.0)
    return (
        a,
        c,
        ok,
        {
            "usable": int(ok.sum()),
            "scale_bound": int(np.sum(ok & ((sd < 0.03) | (sd > 2)))),
            "residual_bound": int(np.sum(abs(b) > 4)),
            "changed": int((a != c).sum()),
        },
    )


def both(h, indices, observed):
    _, mu, _, z, sd = d._past(h)
    cols = indices + 4
    row = np.arange(len(h))[:, None]
    a, b, ok, desc = adjust(observed, mu[row, cols], sd[row, cols])
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    loading = s[:, :3, None] * vt[:, :3] / np.sqrt(z.shape[1])
    low = loading.transpose(0, 2, 1) @ loading
    corr = d._cov(z)
    results = []
    for delta in (a, b):
        ans = {}
        for m, gram in (("ridge", corr), ("neighbor", corr), ("factor", low)):
            residual = d._responses(gram, cols, ok, delta, neighbor=m == "neighbor")
            ans[m] = mu[:, :4] + sd[:, :4] * residual
            assert np.isfinite(ans[m]).all()
        results.append(ans)
    return *results, desc


def panel(tensor, folder, report):
    j = report["repeat"]
    data = samples(tensor, j, False)
    f = folder / ("ab"[j] + ".npz")
    assert hashlib.sha256(f.read_bytes()).hexdigest() == report["raw_sha256"]
    y = data["targets"]
    use, _, _ = score.valid(y)
    assert use.sum() == report["eligible"]
    truth = y[use]
    with np.load(f, allow_pickle=False) as r:
        pos = r["direct_pick"]
        obs = r["direct_obs"]
        before, after, desc = both(data["h"], pos, obs)
        ans = {
            "repeat": j,
            "all_probe_counts": desc,
            "eligible_probe_counts": both(data["h"][use], pos[use], obs[use])[2],
            "eligible": len(truth),
            "methods": {},
        }
        for key, v in before.items():
            np.testing.assert_array_equal(v, r["direct_" + key])
            assert score.summary(v[use], truth) == report["scores"]["direct_" + key]
            bounded = after[key][use]
            hits = {
                "original": score.accuracy(v[use], truth),
                "bounded": score.accuracy(bounded, truth),
                "inside": score.accuracy(r["direct_inside"][use], truth),
            }
            ans["methods"][key] = {
                "score": score.summary(bounded, truth),
                "comparisons": [
                    score.compare(hits, a, b, data["site"][use], data["time"][use] // 4)
                    for a, b in (("bounded", "original"), ("inside", "bounded"))
                ],
            }
    return ans


if __name__ == "__main__":
    tensor = np.load(sys.argv[1], mmap_mode="r", allow_pickle=False)
    reports = json.loads(Path(sys.argv[3]).read_bytes())
    print(
        json.dumps(
            [panel(tensor, Path(sys.argv[2]), r) for r in reports],
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )

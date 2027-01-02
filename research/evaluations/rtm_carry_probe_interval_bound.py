"""R1872. Hindsight limits of keeping, forgetting and restoring a single reply."""

import json

import numpy as np
import rtm_carry_probe_return_bound as limit
import torch

prev = limit.previous
LOCK = "c6198a3248c7fc868d93bc0af665b50af5b9352f1000f204f1d190ffbf32e23b"
KEYS = ("fixedBinary", "fixed", "forget", "gradual", "restore", "free")


def constant(d, t):
    a = d @ d
    b = d @ t
    z = np.clip(b / a, 0.0, 1.0) if a > 0 else 0.0
    return z * (2 * b - z * a)


def segment(d, t):
    n = len(d)
    assert n > 0
    z, gap = limit.pava.solve(np.arange(n), d, t)
    partial = (d * z) @ (2 * t - d * z) + n * gap
    delta = d * (2 * t - d)
    prefix = np.r_[0.0, np.cumsum(delta)]
    # Forget from any point through the final request, or reopen at most once.
    suffix = prefix[-1] - prefix.min()
    window = (prefix - np.minimum.accumulate(prefix)).max()
    values = np.array(
        [
            max(0.0, prefix[-1]),
            constant(d, t),
            suffix,
            partial,
            window,
            np.maximum(delta, 0).sum(),
        ]
    )
    for order in ([0, 1, 3, 5], [0, 2, 3, 5], [0, 2, 4, 5]):
        assert (np.diff(values[order]) >= -1e-10).all()
    return values


def panel(p, q, y, lag):
    later = lag > 0
    d = q - p
    t = y - p
    sums = np.zeros(len(KEYS))
    n = 0
    fixed = 0.0
    k = 0
    for h, z in enumerate(lag):
        fixed += constant(d[h, z > 0], t[h, z > 0])
        for i in np.flatnonzero(z == 1):
            j = i + 1
            while j < len(z) and z[j] > 0:
                j += 1
            np.testing.assert_array_equal(z[i:j], np.arange(1, j - i + 1))
            sums += segment(d[h, i:j], t[h, i:j])
            n += j - i
            k += 1
    assert n == later.sum() and fixed <= sums[1] + 1e-10
    return {
        "n": int(n),
        "segments": k,
        "history": float(fixed / n),
        **dict(zip(KEYS, (sums / n).tolist(), strict=True)),
    }


def report():
    path = prev.trial.PATH.with_name("rtm-autoresearch-1869-return-bound.json")
    assert prev.prev.b.decoder.sha256_file(path) == LOCK
    old = json.loads(path.read_bytes())
    p, _, lag = prev.load(limit.LOCK)
    y = prev.prev.direct.load()[3]
    assert np.isin(y, [0, 1]).all()
    rows = [panel(p[0, j], p[-1, j], y[j], lag[j]) for j in range(3)]
    for r, o in zip(rows, old["panels"], strict=True):
        assert r["n"] == o["n"] and abs(r["free"] - o["arbitrary"]) < 1e-12
    return {
        "run": 1872,
        "source": limit.LOCK,
        "reference": LOCK,
        "newTargets": 0,
        "hindsight": True,
        "panels": rows,
        "predictionMet": bool(
            all(v["fixed"] < 0.0005 for v in rows)
            and any(v["gradual"] >= 0.0005 for v in rows)
        ),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

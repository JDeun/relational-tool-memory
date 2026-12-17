"""R1298. Preserve statistical dependence on the temporary rule through recovery."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_library_read as lib
import torch

age, b, digest = lib.replay.age, lib.b, lib.digest
PATH = lib.score.root / "rtm-autoresearch-1298-coupled.json.gz"
LOCK = "94215b238dfff04bde718b76243f656645ef49006e9fbb24e583b5d9b9ad6cc6"


def infer(first, T, rows, ledger, h, joint=True, error=0.01):
    """Keep a temporary likelihood vector per start and condition on each old rule."""
    n, k = len(rows), len(first)
    assert T.shape == (k, k) and T.min() > 0 and abs(T.sum(1) - 1).max() < 1e-10
    assert h.shape == (1, 2, n)
    begin, end = h[0]
    out = np.zeros((n, 4, 2))
    before = first.copy()
    back = np.zeros(k)
    rule = np.zeros((n, k))
    fault = np.zeros_like(rule)
    evidence = np.ones_like(rule)
    for t, row in enumerate(rows):
        obs, base, same = age.decode(row, ledger.get(t), error)
        u = obs.sum(1)
        z = out[t]
        z[0] = same * (before @ obs)
        z[3] = same * (back @ obs)
        if t:
            # Under faults, confirmations concern A while probes concern B.
            e = evidence[:t]
            if joint:
                denom = e @ T.T
                assert denom.min() > 0
                likelihood = ((e * u) @ T.T) / denom
                success = ((e * obs[:, 1]) @ T.T) / denom
            else:
                denom = e.sum(1, keepdims=True)
                likelihood = (e @ u[:, None]) / denom
                success = (e @ obs[:, 1:]) / denom
            z[1, 1] = same * (rule[:t] * success).sum()
            z[1, 0] = same * (rule[:t] * np.maximum(0, likelihood - success)).sum()
            z[2] = (fault[:t] * likelihood).sum(0) @ base
            rule[:t] *= same * likelihood
            fault[:t] *= likelihood * base.sum(1)
            temp = e * u
            peak = temp.max(1, keepdims=True)
            # Extinct starts retain zero mass regardless of this conditional.
            evidence[1 : t + 1] = np.divide(
                temp, peak, out=np.ones_like(temp), where=peak > 0
            )
        total = z.sum()
        assert total > 0 and z.min() >= 0
        z /= total
        before *= same * u / total
        back *= same * u / total
        back += ((rule[:t] + fault[:t]) * end[:t, None]).sum(0) / total
        for branch in (rule, fault):
            branch[1 : t + 1] = branch[:t] * (1 - end[:t, None]) / total
            branch[0] = 0.5 * begin[t] * before
        if not joint and before.sum() > 0:
            evidence[0] = (before / before.sum()) @ T
        before *= 1 - begin[t]
        assert abs(before.sum() + back.sum() + rule.sum() + fault.sum() - 1) < 1e-10
    return out


def prepare():
    prior = b.fresh.read(lib.PATH)
    assert digest(prior) == LOCK
    matrices = lib.tables()
    results = {}
    times = {}
    errors = {}
    for i, (_, args) in enumerate(lib.replay.cases(range(20))):
        first, _, rows, ledger, h = args
        for k, T in matrices.items():
            for joint in (True, False):
                name = ("joint_" if joint else "start_") + k
                begin = perf_counter()
                y = infer(first, T, rows, ledger, h, joint)
                times.setdefault(name, []).append(perf_counter() - begin)
                ref = np.asarray(prior["states"][k][i])
                np.testing.assert_allclose(y[0], ref[0], rtol=0, atol=1e-12)
                if k in ("frozen", "pooled"):
                    err = float(abs(y - ref).max())
                    assert err < 1e-10
                    errors[name] = max(errors.get(name, 0), err)
                else:
                    results.setdefault(name, []).append(y.tolist())
        if (i + 1) % 32 == 0:
            print(i + 1, file=sys.stderr, flush=True)
    assert len(results) == 6 and all(len(rows) == 192 for rows in results.values())
    return {"run": 1298, "source": LOCK, "states": results, "maxErrors": errors}, times


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--cost", type=Path)
    args = parser.parse_args()
    doc, times = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    if args.cost:
        with args.cost.open("x") as stream:
            json.dump(
                {"run": 1298, "predictions": digest(doc), "secondsPerHistory": times},
                stream,
                sort_keys=True,
                indent=2,
            )
            stream.write("\n")
    print(digest(doc), doc["maxErrors"])
    print({k: float(np.mean(v)) for k, v in times.items()})

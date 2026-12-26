"""R1747. Compare sequential information ceilings at equal verification budgets."""

import json
import sys
from itertools import combinations

import numpy as np
import rtm_trust_cause_allowance as plan
import rtm_trust_cause_stop_dual as audit
import torch


def optimal(gains):
    # At the next arrival we will learn the previous error even without early verification.
    v = [np.zeros((len(gains[0]), gains[-1].shape[1] * 2))]
    for g in reversed(gains):
        next_values = [audit.merge(row) for row in v]
        v = [next_values[0]]
        for k in range(1, len(next_values)):
            v.append(np.maximum(next_values[k], g + next_values[k - 1]))
        v.append(g + next_values[-1])
    return np.stack([row.sum(1) for row in v])


def earned(gains, mask, k):
    total = np.zeros(mask.shape[:-1])
    used = np.zeros_like(mask, int)
    for t, g in enumerate(gains):
        m = (mask >> t) & 1
        used += m
        prefix = m.reshape(*m.shape[:-1], 2 ** (t + 1), -1)
        assert (prefix == prefix[..., :1]).all()
        total += (prefix[..., 0] * g).sum(-1)
    assert (used == k).all()
    return total


def report(lock):
    assert plan.reader.sha(plan.PATH) == lock
    with np.load(plan.PATH, allow_pickle=False) as f:
        for k, v in plan.build().items():
            np.testing.assert_array_equal(f[k], v)
        masks = f["mask"]
    doc, valid, gains, base, prob = audit.held()
    ceiling = optimal(gains)
    np.testing.assert_allclose(
        ceiling[1], audit.certificate(gains, prob)[0], rtol=0, atol=1e-11
    )
    result = {}
    for k in range(9):
        controls = dict(zip(plan.early.NAMES, earned(gains, masks[k], k), strict=True))
        for ids in combinations(range(8), k):
            controls["fixed_" + "".join(str(i + 1) for i in ids)] = sum(
                (gains[t].sum(1) for t in ids), np.zeros_like(base)
            )
        assert all((v <= ceiling[k] + 1e-10).all() for v in controls.values())
        out = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            idx = np.flatnonzero(valid[start : start + 128]) + start
            losses = {
                tag: float((base - v)[idx].mean() / 64) for tag, v in controls.items()
            }
            best = min(losses, key=losses.get)
            bound = float((base - ceiling[k])[idx].mean() / 64)
            if k in (0, 8):
                assert max(abs(v - bound) for v in losses.values()) < 1e-12
            if k == 1:
                for tag in plan.early.NAMES:
                    assert abs(losses[tag] - doc["panels"][name]["brier"][tag]) < 1e-12
            out[name] = {
                "brier": losses,
                "best": best,
                "floor": bound,
                "maxGain": losses[best] - bound,
            }
        result[k] = out
    return {
        "run": 1747,
        "exploratory": True,
        "source": lock,
        "trial": audit.REF,
        "budgets": result,
        "notExcluded": [
            k
            for k, m in result.items()
            if min(x["maxGain"] for x in m.values()) >= 0.0005
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

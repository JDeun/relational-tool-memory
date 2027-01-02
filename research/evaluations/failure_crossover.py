"""Diagnostic only. Hold the exact selected observations fixed for both readers."""

import hashlib
import json
import lzma
from itertools import product

import numpy as np
from check_failure import ROOT, SHA
from failure_plan import plan


def infer(law, x, y):
    """Choose a label with no access to the selector's final answer or unused replies."""
    outcome = np.arange(2)
    observed_x = (x[:, None] == outcome) | (x[:, None] < 0)
    observed_y = (y[:, None] == outcome) | (y[:, None] < 0)
    belief = (law * observed_x[:, None, :, None] * observed_y[:, None, None, :]).sum(
        axis=(2, 3)
    )
    assert np.all(belief.sum(axis=1) > 0)
    belief /= belief.sum(axis=1, keepdims=True)
    return (belief >= belief.max(axis=1, keepdims=True) - 1e-12).argmax(1)


def crossover(select, read, n, costs, replies, truth, oracle):
    b = len(n)
    idx = np.arange(b)
    first = plan(select, n, costs)
    expected = np.zeros(b)
    actual = np.zeros(b, dtype=int)
    visited = np.zeros(b, dtype=int)
    cost = np.zeros(b)
    calls = np.zeros(b, dtype=int)
    for x, y in product(range(2), repeat=2):
        ox = np.where(first == 3, x, -1)
        oy = np.where(first == 4, y, -1)
        second = np.where(first >= 3, plan(select, n, costs, ox, oy), -1)
        ox = np.where(second == 3, x, ox)
        oy = np.where(second == 4, y, oy)
        answer = infer(read, ox, oy)
        fees = costs[:, 0] * (ox >= 0) + costs[:, 1] * (oy >= 0)
        hit = (replies[:, 0] == x) & (replies[:, 1] == y)
        actual[hit] = answer[hit]
        calls[hit] = ((ox >= 0).astype(int) + (oy >= 0))[hit]
        cost[hit] = fees[hit]
        visited += hit
        expected += oracle[idx, answer, x, y] * n - oracle[:, :, x, y].sum(1) * fees
    assert np.all(visited == 1)
    return {
        "both": (actual == truth).astype(int),
        "cost": cost,
        "calls": calls,
        "net": n * (actual == truth) - cost,
        "expected": expected,
    }


def decompose(rows):
    # A key is selector first, then reader. d=direct and m=neural memory.
    result = {}
    for metric in ("both", "net", "expected"):
        dd, dm, md, mm = (rows[k][metric] for k in ("dd", "dm", "md", "mm"))
        selection = ((md - dd) + (mm - dm)) / 2
        decision = ((dm - dd) + (mm - md)) / 2
        assert abs(selection + decision - (mm - dd)) < 1e-7
        result[metric] = {"selection": selection, "reader": decision, "total": mm - dd}
    return result


def audit(payload, scores, model):
    data = payload["methods"]
    names = {"m": model, "d": "direct"}
    laws = {k: np.asarray(data[name]["joint"]) for k, name in names.items()}
    group = np.array(payload["group"])
    args = [
        np.asarray(payload[k]) for k in ("n", "costs", "replies", "truth", "oracle")
    ]
    arrays = {
        a + b: crossover(laws[a], laws[b], *args) for a, b in product(names, repeat=2)
    }
    result = {}
    for a in names:
        for metric in ("calls", "cost"):
            assert np.array_equal(arrays[a + "m"][metric], arrays[a + "d"][metric])
    for key, mask in [("all", group >= 0)] + [
        ("group" + str(i), group == i) for i in range(4)
    ]:
        totals = {
            k: {metric: v[mask].sum().item() for metric, v in z.items()}
            for k, z in arrays.items()
        }
        for a, name in names.items():
            orig = scores[name][key]
            for metric, v in totals[a + a].items():
                target = (
                    orig["n1"] + 2 * orig["n2"] if metric == "calls" else orig[metric]
                )
                assert abs(target - v) < 1e-7
        result[key] = {"totals": totals, "difference": decompose(totals)}
    return result


def main():
    scores = json.loads((ROOT / "summary.json").read_bytes())
    report = {}
    for s, digest in SHA.items():
        raw = (ROOT / (s + ".json.xz")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        trial = json.loads(lzma.decompress(raw))
        report[s] = {
            m: audit(trial, scores[s]["scores"], m + "_inside") for m in ("pool", "gru")
        }
    print(json.dumps(report, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()

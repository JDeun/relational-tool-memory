"""R3777-3788. Post-test reachability on the two R3664 return deficits."""

import json
import math
from collections import defaultdict
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_persistence as prior
import rtm_carry_online_budget_replication_checks as checks
import torch

seal = checks.seal
LOCK = "25f51fbd2d4d8fa62beda2b1817218bccf91fbc4ab1977543c07f46c666bf340"
HEAD = "9666b72338e90e7bbea666bc8d9988266b4c1d0c"


def keys(docs):
    raw = []
    for i in range(4):
        with np.load(seal.predict.output(i)) as z:
            raw.append(
                {k: z[k] for k in ("x", "initial_index", "refresh_index", "use")}
            )
    x, index = np.unique(
        np.concatenate([r["x"] for r in raw]), axis=0, return_inverse=True
    )
    mapping = np.split(index.ravel(), np.cumsum([len(r["x"]) for r in raw])[:-1])
    data = {"x": x}
    for i, (r, m, d) in enumerate(zip(raw, mapping, docs, strict=True)):
        np.testing.assert_array_equal(x[m], r["x"])
        data[f"{i}_initial_index"] = m[r["initial_index"]]
        data[f"{i}_refresh_index"] = m[r["refresh_index"]]
        data[f"{i}_initial_use"] = np.ones(256, bool)
        data[f"{i}_refresh_use"] = r["use"]
        np.testing.assert_array_equal(r["use"], d["steps"][:, 6] > d["steps"][:, 5] + 2)
    return data


def joint(records):
    unit = 2**64
    counts = [r[-1] for r in records]
    common = math.lcm(*counts)
    for rows, _ in records:
        for values in rows:
            for v in values[2:]:
                unit = max(unit, float(v).as_integer_ratio()[1])

    def integer(v):
        n, d = float(v).as_integer_ratio()
        return n * (unit // d)

    coeff = defaultdict(lambda: [0, 0, 0])
    exact = defaultdict(list)
    perfect = 0
    for rows, count in records:
        for key, label, one, ab, two, w in rows:
            p, s, q = map(integer, (one, ab, two))
            y = int(label) * unit
            weight = integer(w) * (common // count)
            term = coeff[int(key)]
            term[0] += weight * ((y - p) ** 2 - (y - s) ** 2)
            term[1] += 2 * weight * (y - s) * (q - s)
            term[2] += weight * (q - s) ** 2
            close = min(max(y, min(s, q)), max(s, q))
            perfect += weight * ((y - p) ** 2 - (y - close) ** 2)
            exact[int(key)].append(
                (
                    F(float(w)) / (4 * count),
                    int(label) - F(float(one)),
                    int(label) - F(float(ab)),
                    F(float(two)) - F(float(ab)),
                )
            )
    low = slack = 0
    for c, b, a in coeff.values():
        floor, width = prior.old.optimum(c, b, a)
        low += floor
        slack += width
    denominator = unit**3 * 4 * common
    value = F(0)
    for group in exact.values():
        b = sum(w * z * d for w, _, z, d in group)
        a = sum(w * d * d for w, _, _, d in group)
        alpha = min(1, max(0, b / a)) if a else 0
        value += sum(w * (x * x - (z - alpha * d) ** 2) for w, x, z, d in group)
    assert F(low, denominator) <= value <= F(low + slack, denominator)
    assert value <= F(perfect, denominator)
    return {
        "shared": float(value),
        "active": len(coeff),
        "negative": bool(value < 0),
        "width": slack / denominator,
        "request": perfect / denominator,
    }


def analyze(t, s, docs, panels, data, ref):
    key = f"usual/{s}/matchedReturn"
    assert ref["rows"][key]["internal"] < 0
    grouped = defaultdict(list)
    separate = defaultdict(list)
    errors = []
    for i, (doc, (y, masks)) in enumerate(zip(docs, panels, strict=True)):
        w = doc["prob"][t]
        mask = masks["matchedReturn"].copy()
        mask[128:] = False
        count = int(mask.sum())
        old = ref["panels"][i][key]
        assert count == old["count"]
        p, ab, q = [doc[k][t] for k in ("one", "ab", "two")]
        raw = np.zeros((4, 256, 9, 64))
        shared = seal.common(doc)
        for seed in range(5):
            pred = seal.forecasts(doc, t, seed, shared)[[0, 5, 9, 8]]
            raw += ((p - y[:, None]) ** 2 - (pred - y[:, None]) ** 2) / 5
        check = (raw * w[..., None]).sum(2)[:, mask].mean(-1)
        errors.extend(
            abs(
                check
                - [
                    old["mean"][k]
                    for k in ("internal", "relationOff", "within", "full")
                ]
            )
        )
        bank = prior.representations(data, i, t, doc["steps"], p, ab, q)
        for name, idx in bank.items():
            if name == "pathRead":
                idx = idx + 2 * 9 * 256 * i
            left, right = (p, ab + 0.8 * (q - ab)) if name == "fallback" else (ab, q)
            per = prior.old.exact(y, p, left, right, w, idx, mask)
            separate[name].append(per["byInputUpper"])
            h, j, r = np.where(
                mask[:, None, :] & (w[..., None] > 0) & ((p != left) | (p != right))
            )
            values = zip(
                idx[h, j, r],
                y[h, r],
                p[h, j, r],
                left[h, j, r],
                right[h, j, r],
                w[h, j],
                strict=True,
            )
            grouped[name].append((list(values), count))
    scores = {}
    for name, records in grouped.items():
        item = joint(records)
        avg = float(np.mean(separate[name]))
        assert item["shared"] <= avg + 1e-15
        if name == "fallback":
            assert item["shared"] >= 0
        elif name == "pathRead":
            assert abs(item["shared"] - avg) < 1e-15
        scores[name] = {**item, "separate": avg, "panels": separate[name]}
    assert max(errors) < 1e-15
    return {
        "counts": [n for _, n in grouped["same"]],
        "maxError": float(max(errors)),
        "bounds": scores,
    }


def report():
    assert seal.sha(checks.PATH) == LOCK
    ref = json.loads(checks.PATH.read_text())
    entries, key, docs = seal.load()
    head, hashes, panels = checks.trial.outcomes(entries, key)
    assert head == HEAD == ref["publication"] and ref["seal"] == key
    assert ref["sources"] == {str(k): v for k, v in hashes.items()}
    data = keys(docs)
    rows = {
        s: analyze(t, s, docs, panels, data, ref) for t, s in enumerate(seal.SCHEDULES)
    }
    return {
        "run": 3788,
        "registration": "33188dc7",
        "publication": head,
        "source": LOCK,
        "unique": len(data["x"]),
        "schedules": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), indent=2, sort_keys=True, allow_nan=False))

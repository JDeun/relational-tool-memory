"""Check matched causal worlds and exact information bound, after sealing."""

import hashlib
import json
import lzma
from math import comb
from pathlib import Path

import numpy as np
from crew_release import twins

ROOT = Path(__file__).resolve().parents[1] / "results" / "rtm-crew-492"
SHA = "3f891cd48e3dd3b95fc567cccbba28fb0c90942397cb1475ecd48d7c242aa8e2"


def likelihood(k):
    return sum(e**k * (1 - e) ** (12 - k) for e in (0.15, 0.35))


def sign(k):
    return (likelihood(k) - likelihood(12 - k)) / (likelihood(k) + likelihood(12 - k))


def exact():
    net = forced = tests = mass = 0.0
    for k in range(13):
        for collision in (0, 1):
            for cost in (0.05, 0.16, 0.26, 0.40):
                w = comb(12, k) * (likelihood(k) + likelihood(12 - k)) / 32
                delta = 0.336 * abs(sign(k) * (1 - 1.68 * collision))
                net += w * (0.5 + max(0, delta - cost))
                forced += w * (0.5 + delta)
                tests += w * (delta > cost)
                mass += w
    assert abs(mass - 1) < 1.0e-10
    return {"net": net, "forced": forced, "tests": tests}


def expected(p, decision, test, price):
    correct = np.where(decision == 0, p, 1 - p).mean(1)
    return float(np.where(test, correct - price, 0.5).sum())


def audit(item):
    e = twins(item["tag"])
    for key, x in vars(e).items():
        assert np.array_equal(x, item["cases"][key])
    assert np.all(e.active.sum(1) == 1) and np.all(e.z.sum(1) == 1)
    k = (e.history[:, :, 0] != e.history[:, :, 1]).sum(1)
    signed = sign(k) * (1 - 1.68 * (e.f == e.y))
    bound = 0.5 + 0.336 * signed[:, None] * np.array([-1, 1])
    best_gain = np.abs(0.336 * signed)
    rows = {}
    for name, entry in item["methods"].items():
        p = np.asarray(entry["p"])
        assert p.shape == (256, 2) and np.all((0 <= p) & (p <= 1))
        decision = (p < 0.5).astype(int)
        forced = decision[np.arange(len(p))[:, None], e.active]
        test = np.abs(p - 0.5).mean(1) > e.price + 1.0e-10
        actual = np.where(test[:, None], forced, 0)
        assert np.array_equal(test, entry["test"])
        assert np.array_equal(actual, entry["station"])
        win = (actual != e.z).sum(1)
        assert np.all(win[~test] == 1)
        # One pair is one priced opportunity. The two equally likely outcomes share the price.
        rows[name] = {
            "forced": int((forced != e.z).sum()),
            "correct": int(win.sum()),
            "trials": len(test),
            "tests": int(test.sum()),
            "overpriced": int((test & (e.price == 0.4)).sum()),
            "cost": float(e.price[test].sum()),
            "net": float(win.sum() / 2 - e.price[test].sum()),
            "expected": expected(bound, decision, test, e.price),
            "expected_forced": float(
                np.where(decision == 0, bound, 1 - bound).mean(1).sum()
            ),
            "wrong_test": int((test != (best_gain > e.price)).sum()),
            "answer_changed": int((decision[:, 0] != decision[:, 1]).sum()),
        }
    limit = float((0.5 + np.maximum(0, best_gain - e.price)).sum())
    assert all(v["expected"] <= limit + 1e-6 for v in rows.values())
    gates = {}
    for arch in ("qwen", "gemma"):
        keys = ["direct"] + [
            arch + "_" + c for c in ("off", "hold", "negative", "late", "refit")
        ]
        gates[arch] = {
            m: rows[arch + "_inside"][m] - max(rows[j][m] for j in keys)
            for m in ("correct", "forced", "net")
        }
    return {
        "metrics": rows,
        "upper_net": limit,
        "upper_forced": float((0.5 + best_gain).sum()),
        "margins": gates,
    }


def main():
    raw = (ROOT / "release.json.xz").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    items = json.loads(lzma.decompress(raw))
    assert [item["tag"] for item in items] == ["a", "b"]
    print(
        json.dumps(
            {"population": exact(), **{v["tag"]: audit(v) for v in items}},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

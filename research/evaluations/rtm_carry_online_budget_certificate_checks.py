"""Independently verify the compact split tree and all inequalities in R3352."""

import hashlib
import json
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(tag, expected):
    raw = (ROOT / f"rtm-autoresearch-{tag}.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    return json.loads(raw)


def maximum(b, a, lo, hi):
    assert lo <= hi and a >= 0
    choices = [lo, hi]
    if a:
        choices.append(min(hi, max(lo, b / (2 * a))))
    return max(b * x - a * x * x for x in choices)


def test(panel, proof, target, tol, dims=4, depth_limit=48):
    # Consume a prefix tree. Each leaf supplies one interval for each of
    # the coordinates via the interleaved binary digits of its address.
    rows = panel["coefficients"]

    def extract(k):
        return [[Fraction(x) for x in row] for row in rows[k]]

    whole = [extract(k) for k in rows if k.endswith("/all")]
    guard = {k: extract(k) for k in rows if not k.endswith("/all")}
    assert len(whole) == 8 and len(guard) == 40
    avg = [[sum(row[j][k] for row in whole) / 8 for k in range(dims)] for j in range(2)]

    def upper(pair, address):
        total = Fraction(0)
        for j in range(dims):
            bits = address[j::dims]
            index = int("0" + bits, 2)
            unit = Fraction(1, 2 ** len(bits))
            total += maximum(pair[0][j], pair[1][j], index * unit, (index + 1) * unit)
        assert isinstance(total, Fraction)
        return total

    tree = iter(proof["tree"])
    deepest = 0
    volume = Fraction(0)
    failures = []
    quality = []

    def visit(address):
        nonlocal deepest, volume
        symbol = next(tree)
        deepest = max(deepest, len(address))
        assert len(address) <= depth_limit
        if symbol == "S":
            visit(address + "0")
            visit(address + "1")
            return
        volume += Fraction(1, 2 ** len(address))
        if symbol == "T":
            best = upper(avg, address)
            assert best + tol < target
            quality.append(best)
        else:
            assert symbol == "G"
            missing = {
                k: upper(v, address)
                for k, v in guard.items()
                if upper(v, address) < -tol
            }
            assert len(missing) >= 5
            failures.append((address, missing))

    visit("")
    assert next(tree, None) is None and volume == 1
    assert proof["excluded"] and not proof["unresolved"]
    assert proof["depth"] == deepest and len(proof["tree"]) == proof["nodes"] <= 200000
    assert proof["byMean"] == len(quality) and proof["byLoss"] == len(failures)
    return float(max(quality) * 10**6), failures


def verify():
    doc = read(
        "3352-certificate",
        "ce5e2a7a03d5996ff9ae54d10ad01c5d0afe53fa6ae04fc13431819e00133073",
    )
    raw = read("3344-frontier", doc["source"])
    refs = [
        read("3312-refresh", raw["baseline"]),
        read("3336-interval-score", raw["interval"]),
    ]
    controls = {
        "direct",
        "mixed",
        "mlp",
        "linearized",
        "relationOff",
        "full",
        "common20",
    }
    scores = [
        (m, n)
        for r in refs
        for k, m, n in zip(r["methods"], r["mean"], r["losses"], strict=True)
        if k in controls
    ]
    assert (
        len(scores) == 14
        and min(n for _, n in scores) == doc["limit"] == raw["limit"] == 4
    )
    target = Fraction(max(m for m, _ in scores))
    assert target == Fraction(raw["target"]) == Fraction(doc["target"])
    tol = Fraction(1, 10**12)
    assert tol == Fraction(doc["tolerance"])
    assert set(doc["proofs"]) == set(raw["models"]) == {"3312", "3336", "full"}
    for name, proof in doc["proofs"].items():
        bound, failures = test(raw["models"][name], proof, target, tol)
        print(name, "mean bound on T leaves", bound)
        for address, missing in failures:
            print(
                "guard leaf", address, {k: float(v * 10**6) for k, v in missing.items()}
            )


if __name__ == "__main__":
    verify()

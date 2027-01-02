"""Communication limits for two fixed probes. All scores use exact integer mass."""

import json
import sys
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path

import numpy as np


def functions(width):
    return list(product((0, 1), repeat=width))


@lru_cache(None)
def decisions(a, b, direction):
    """Independently enumerate deterministic local encoders and decoders."""
    if direction == "rl":
        # Swap observation axes and reverse the two label bits.
        reverse = decisions(b, a, "lr").reshape(-1, b, a).transpose(0, 2, 1)
        return ((reverse % 2) * 2 + reverse // 2).reshape(-1, a * b)
    policies = set()
    for f in functions(a):
        channel = functions(a) if direction == "lr" else [[0] * a]
        for message in channel:
            for g in functions(b * (2 if direction == "lr" else 1)):
                policies.add(
                    tuple(
                        2 * f[x] + g[b * message[x] + y]
                        for x, y in product(range(a), range(b))
                    )
                )
    return np.asarray(sorted(policies))


def brute(w, direction):
    a, b = w.shape[:2]
    codes = decisions(a, b, direction)
    return int(w.reshape(-1, 4)[np.arange(a * b), codes].sum(1).max())


def scores(w):
    a, b = w.shape[:2]
    full = w.max(axis=(2, 3)).sum()
    # Choose the left function. The right function can now optimize each
    # of its local replies separately without receiving the left observation.
    local = max(w[np.arange(a), :, f, :].sum(0).max(1).sum() for f in functions(a))
    lr = w.max(3).sum(1).max(1).sum()
    rl = w.max(2).sum(0).max(1).sum()
    # With both probes held by one side it can send the other output bit.
    assert a * b == 4 and local <= min(lr, rl) and max(lr, rl) <= full
    exact = [int(local), int(lr), int(rl)]
    assert exact == [brute(w, k) for k in ("local", "lr", "rl")]
    return [*exact, int(full)]


def one(catalog, weights):
    values = []
    pairs = list(combinations(range(14), 2))
    for i, j in pairs:
        n_left = (i < 7) + (j < 7)
        w = np.zeros((2**n_left, 2 ** (2 - n_left), 2, 2), dtype=np.int64)
        for record, mass in zip(catalog, weights, strict=True):
            l = r = 0
            for k in (i, j):
                val = record["hits"][k]
                if k < 7:
                    l = l * 2 + val
                else:
                    r = r * 2 + val
            u, v = record["labels"]
            w[l, r, u, v] += mass
        values.append(scores(w))
    local, lr, rl, full = map(max, zip(*values, strict=True))
    peak = max(f - l for l, _, _, f in values)
    return {
        "local": local,
        "lr": lr,
        "rl": rl,
        "one_bit": max(lr, rl),
        "both": full,
        "best_pair_gap": full - local,
        "largest_pair_gap": peak,
        "useful_pairs": sum(l < f for l, _, _, f in values),
        "local_pair": list(
            pairs[next(i for i, v in enumerate(values) if v[0] == local)]
        ),
        "central_pair": list(
            pairs[next(i for i, v in enumerate(values) if v[-1] == full)]
        ),
    }


def report(catalog, limits, result):
    data = {}
    for tag in ("A", "B"):
        details = {}
        for key, mass in result["panels"][tag]["mass"].items():
            r = one(catalog[tag], mass)
            assert r["both"] == limits[tag]["per_old"][key][2]
            details[key] = r
        out = {
            k: sum(r[k] for r in details.values())
            for k in ("local", "lr", "rl", "one_bit", "both", "useful_pairs")
        }
        out.update(
            histories=len(details),
            pairs=91 * len(details),
            need=sum(r["best_pair_gap"] > 0 for r in details.values()),
            avoidable=sum(
                r["best_pair_gap"] == 0 and r["largest_pair_gap"] > 0
                for r in details.values()
            ),
            adaptive=limits[tag]["adaptive"],
            details=details,
        )
        data[tag] = out
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks required")
    print(
        json.dumps(
            report(*(json.loads(Path(p).read_bytes()) for p in sys.argv[1:])),
            sort_keys=True,
            separators=(",", ":"),
        )
    )

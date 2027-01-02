"""R4979. Test whether any nontrivial R4978 mixture must harm a protected slice."""

import argparse
import hashlib
import itertools
import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np

ROOT = Path("research/results")
LOCK = "c3426a07b1c4a3b14818a45f4a4b4ead0e5b324b9c7620eb68562ca3f972b5d0"
REG = "84958a65d4dd4c2bb8cc3a7d13d7b961e6bba353"
LIMIT = F(-1, 10**12)
DIRECTIONS = (3, 6, 1, 2)
GROUPS = ("unchanged", "corrected")
METHODS = (
    "internal",
    "direct",
    "relationOff",
    "linearized",
    "mlp",
    "untied",
    "probability",
    "corrected",
)
ARMS = ("Qwen4388", "Gemma4388", "Qwen4476")
NAMES = [
    f"{g}/{end}/{act}"
    for g in GROUPS
    for end in ("low", "high")
    for act in ("usual", "fast")
]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def interval(a, b):
    # For each coordinate we need t*a + (1-t)*b <= LIMIT.
    lower, upper = F(0), F(1)
    for x, y in zip(a, b, strict=True):
        if x > y:
            upper = min(upper, (LIMIT - y) / (x - y))
        elif x < y:
            lower = max(lower, (LIMIT - y) / (x - y))
        elif y > LIMIT:
            return None
    if lower > upper or lower >= 1 or upper <= 0:
        return None
    t = (lower + upper) / 2
    assert 0 < t < 1 and all(
        t * x + (1 - t) * y <= LIMIT for x, y in zip(a, b, strict=True)
    )
    return t


def inspect(g, keys):
    assert g.shape == (4, 2, 24, 9, 9) and not g[..., 0, 0].any()
    np.testing.assert_array_equal(g, g.swapaxes(-2, -1))
    # Reconstruct the entire gain matrix from the two marginal action vectors.
    b = g[..., 0, :]
    gram = b[..., None, :] + b[..., :, None] - g
    v = np.array(
        [[i == 1, i == 2, j == 1, j == 2] for i in range(3) for j in range(3)], float
    )
    np.testing.assert_array_equal(v[list(DIRECTIONS)], np.eye(4))
    h = gram[..., list(DIRECTIONS), :][..., list(DIRECTIONS)]
    slopes = b[..., list(DIRECTIONS)]
    diff = max(float(abs(slopes @ v.T - b).max()), float(abs(v @ h @ v.T - gram).max()))
    low = float(np.linalg.eigvalsh(h).min())
    assert low > -1e-14 and diff < 1e-14
    # A zero squared change in every cell also means exact equality of the rows.
    active = []
    for s in range(2):
        for i, d in enumerate(DIRECTIONS):
            if not gram[:, s, :, d, d].any():
                np.testing.assert_array_equal(g[:, s, :, d], g[:, s, :, 0])
                assert not b[:, s, :, d].any()
            else:
                assert gram[:, s, :, d, d].max() > 0
                active.append((s, i))
    assert active
    rows = {
        k: [sum(F(x) for x in slopes[:, s, j, i]) / 2 for s, i in active]
        for j, k in enumerate(keys)
        if not k.endswith("/all")
    }
    assert len(rows) == 20
    singles = [k for k, r in rows.items() if max(r) <= LIMIT]
    pairs = []
    for a, c in itertools.combinations(rows, 2):
        t = interval(rows[a], rows[c])
        if t is not None:
            pairs.append((a, c, t))
    answer = {
        "active": [NAMES[4 * s + i] for s, i in active],
        "singles": singles,
        "pairCount": len(pairs),
        "reconstructionError": diff,
        "minGramEigenvalue": low,
        "witness": None,
    }
    if not singles and not pairs:
        return answer
    if singles:
        a = c = singles[0]
        t = F(1)
    else:
        a, c, t = pairs[0]
    deriv = [t * x + (1 - t) * y for x, y in zip(rows[a], rows[c], strict=True)]
    assert max(deriv) <= LIMIT
    answer["witness"] = {
        "slices": [a, c],
        "firstWeight": str(t),
        "slopes": [str(x) for x in deriv],
        "largestSlope": float(max(deriv)),
    }
    return answer


def report():
    score = ROOT / "rtm-autoresearch-4978-split-score.json"
    assert sha(score) == LOCK
    meta = json.loads(score.read_text())
    keys = meta["keys"]
    assert len(set(keys)) == len(keys) == 24 and len(meta["inputs"]) == 4
    panels = []
    for j, ref in enumerate(meta["inputs"]):
        p = ROOT / f"rtm-autoresearch-{4974 + j}-split-head.npz"
        assert sha(p) == ref
        with np.load(p) as z:
            assert (
                int(z["run"]) == 4974 + j
                and str(z["registration"]) == meta["registration"]
            )
            assert tuple(z["groups"]) == GROUPS and tuple(z["methods"]) == METHODS
            assert tuple(z["arms"]) == ARMS and z["keys"].tolist() == keys
            assert tuple(z["actions"]) == ("first", "usual", "fast")
            panels.append(z["gains"])
    data = np.stack(panels)
    assert data.shape == (4, 2, 24, 3, 8, 9, 9) and np.isfinite(data).all()
    results = {
        a: {n: inspect(data[:, :, :, i, m], keys) for m, n in enumerate(METHODS)}
        for i, a in enumerate(ARMS)
    }
    return {
        "run": 4979,
        "registration": REG,
        "score": LOCK,
        "inputs": meta["inputs"],
        "cutoff": str(LIMIT),
        "results": results,
    }


def test():
    assert interval([F(-3), F(1)], [F(1), F(-3)]) == F(1, 2)
    assert interval([F(-1), F(1)], [F(1), F(-1)]) is None
    assert interval([LIMIT], [F(2)]) is None
    assert interval([LIMIT], [LIMIT]) == F(1, 2)
    assert interval([LIMIT - 1, LIMIT + 1], [LIMIT + 1, LIMIT - 1]) == F(1, 2)
    keys = [f"guard/{j}" for j in range(20)] + [f"{j}/all" for j in range(4)]
    a = np.zeros((4, 2, 24, 9, 9))
    for j in range(24):
        # Unit residual. Each endpoint's two moves have opposite signs.
        u, v = (-3, 1) if j % 2 else (1, -3)
        step = np.array([x + y for x in (0, u, v) for y in (0, u, v)]) * 0.01
        a[:, :, j] = step[:, None] + step[None, :] - np.outer(step, step)
    r = inspect(a, keys)
    assert not r["singles"] and r["pairCount"] == 100 and len(r["active"]) == 8
    a[:] = a[:, :, 0:1].copy()
    assert not inspect(a, keys)["witness"]
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    assert test()
    print(
        json.dumps(
            True if p.parse_args().check else report(),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )

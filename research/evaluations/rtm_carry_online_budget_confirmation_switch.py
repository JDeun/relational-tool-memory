"""R5477. Hindsight ceilings for changing a readout inside a history."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

REG = "9a22cb010a2963038c160ec6187e0f0b42d1b9af"
ROOT = Path("research/results")
DEST = ROOT / "rtm-autoresearch-5477-switch-ceiling.json"
LOCK = "ba1bf6b13e1c78d869fca87f2d83d9c78f66a0e652cf74797716b3ac0c6bfacf"
SETS = {"internal": [0, 15, 8], "direct": [3, 18, 12], "off": [1, 16, 9]}
MODES = ("fixed", "regular", "once", "twice", "four", "unlimited")


def bounds(x, steps):
    if (
        x.ndim != 3
        or steps.shape != (len(x), 2)
        or x.shape[1] < 5
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid sequence")
    if not (
        (steps[:, 0] > 0) & (steps[:, 0] < steps[:, 1]) & (steps[:, 1] < x.shape[1])
    ).all():
        raise ValueError("Missing observations")
    # Best cumulative gain ending in each action with at most k switches.
    best = np.repeat(x[:, None, 0, :], 5, axis=1)
    regular = x[:, 0, :].copy()
    for q in range(1, x.shape[1]):
        best[:, 1:] = np.maximum(best[:, 1:], best[:, :-1].max(-1, keepdims=True))
        best += x[:, None, q, :]
        use = (steps == q).any(1)
        regular[use] = regular[use].max(1, keepdims=True)
        regular += x[:, q, :]
    fixed, one, two, _, four = best.max(-1).T
    unlimited = x.max(-1).sum(-1)
    result = np.stack([fixed, regular.max(-1), one, two, four, unlimited], axis=-1)
    np.testing.assert_allclose(fixed, x.sum(1).max(-1), atol=1e-12, rtol=0)
    assert (np.diff(result[:, [0, 2, 3, 4, 5]], axis=1) >= -1e-12).all()
    assert (result[:, 0] <= result[:, 1] + 1e-12).all() and (
        result[:, 1] <= result[:, 3] + 1e-12
    ).all()
    return result / x.shape[1]


def load(folder, i, old):
    with np.load(folder / f"old-panel-{i}.npz") as z:
        gain = z["gain"]
    assert gain.shape == (2, 2, 2, 256, 64, 26) and not gain[..., 20].any()
    assert sha256(gain.tobytes()).hexdigest() == old["gainHashes"][i]
    archive = json.loads(
        (ROOT / "rtm-autoresearch-5259-variance-commitment.json").read_text()
    )
    f = ROOT / f"rtm-autoresearch-{5233 + i}-replication-inputs.npz"
    assert sha256(f.read_bytes()).hexdigest() == archive["files"][str(f)]
    with np.load(f) as z:
        steps = z["steps"]
    assert steps.shape == (256, 8)
    return gain, steps[:, 6:8]


def evaluate(gains, steps):
    xs = []
    obs = np.tile(steps, (8, 1))
    for group in SETS.values():
        pair = []
        for keep in (False, True):
            cols = group + [20] if keep else group
            x = np.take(gains, cols, axis=-1).reshape(-1, 64, len(cols))
            y = bounds(x, obs).reshape(2, 2, 2, 2, 4, 32, len(MODES))
            pair.append(y.mean(-2))
        assert (pair[1] >= pair[0] - 1e-12).all()
        xs.append(pair)
    return np.stack(xs)


def report(folder):
    file = ROOT / "rtm-autoresearch-5475-history-ceiling.json"
    assert sha256(file.read_bytes()).hexdigest() == LOCK
    old = json.loads(file.read_text())
    x = np.stack([evaluate(*load(folder, i, old)) for i in range(4)])
    assert x.shape == (4, 3, 2, 2, 2, 2, 2, 4, 6)
    mean = x.mean((0, 3, 4, 6, 7)).transpose(2, 0, 1, 3)
    for z, name in enumerate(SETS):
        fixed = mean[:, z, 0, 0]
        upper = np.array(old["means"])[:, old["setOrder"].index(name), -1]
        assert (fixed <= upper + 1e-12).all()
        if name == "direct":
            np.testing.assert_allclose(fixed, upper, rtol=0, atol=1e-12)
    return {
        "run": 5477,
        "registration": REG,
        "input": LOCK,
        "oracleOnly": True,
        "sets": SETS,
        "order": list(SETS),
        "allowFirst": [False, True],
        "modes": MODES,
        "arms": old["arms"],
        "meanAxes": "backbone set first mode",
        "means": mean.tolist(),
        "blockAxes": "panel set first schedule error backbone environment family mode",
        "blocks": x.tolist(),
        "target": old["target"],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("cache", type=Path)
    doc = report(p.parse_args().cache)
    if not DEST.exists():
        with DEST.open("x") as fp:
            print(json.dumps(doc, allow_nan=False, sort_keys=True), file=fp)
    assert json.loads(DEST.read_text()) == json.loads(json.dumps(doc))
    print(sha256(DEST.read_bytes()).hexdigest())
    print(np.round(1e6 * np.asarray(doc["means"]), 4))

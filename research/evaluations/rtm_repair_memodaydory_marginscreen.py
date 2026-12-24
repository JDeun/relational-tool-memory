"""Training-only leave-situation-out checks for squared hinge corrections."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_weight as previous
from rtm_repair_memodaydory_margincheck import check
from rtm_repair_memodaydory_marginfit import LOSSES, PATHS, fit

REG = "db514a2a152e19db47778d2baf1ddfccb2740a78"
FOCUS = io.ROOT / "rtm-dory2-cpu-focus-4683bbc25" / "focusfit.npz"
FOCUS_HASH = "5cbc0546e760b96fae68f46fe13c5c0772f450cf7c17b7aad6d0c215be177f6a"
META = {
    "registration": REG,
    "inputs": [previous.TRAIN, previous.source.PINS[9749], FOCUS_HASH],
    "axes": ["training set", "path", "loss", "held training row"],
    "sets": ["pilot", "focus"],
    "paths": list(PATHS),
    "loss": list(LOSSES),
    "note": "One loop. Unclipped first-order RTM estimated with held gradients. L2 movement is a hidden-state displacement only for RTM.",
}


def inputs():
    train, y = previous.inputs()
    if io.sha(FOCUS) != FOCUS_HASH:
        raise ValueError("Unexpected focus training")
    with np.load(FOCUS) as second:
        return [
            ({k: bank[k][0] for k in ("base", "pre", "x", "z")}, labels)
            for bank, labels in ((train, y), (second, second["y"]))
        ]


def fold(train, y):
    if np.shape(y) != (16,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected sixteen binary labels")
    b = train["base"].astype(float)
    scores = np.full((3, 2, len(y)), np.nan)
    strength = np.full_like(scores, np.nan)
    audit = []
    for j in range(4):
        use = np.arange(16) // 4 != j
        for i, name in enumerate(PATHS):
            x = train["z" if name == "directZ" else "x"].astype(float)
            pre = train["pre"][use] if name == "rtm" else None
            for k, loss in enumerate(LOSSES):
                args = (x[use], b[use], y[use], pre)
                w, v = fit(*args, loss)
                audit.append(check(*args, w, v, loss))
                move = (x[~use] @ w) @ v
                delta = (
                    (move * train["pre"][~use]).sum(1)
                    if pre is not None
                    else move[:, 0]
                )
                strength[i, k, ~use] = np.linalg.norm(move, axis=1)
                scores[i, k, ~use] = b[~use] + delta
    if not np.isfinite(scores).all() or not np.isfinite(strength).all():
        raise ValueError("Nonfinite estimate")
    return scores, strength, audit


def generate():
    scores, norm, records = zip(*(fold(*v) for v in inputs()), strict=True)
    return {"scores": np.stack(scores), "norm": np.stack(norm)}, [
        d for row in records for d in row
    ]


def freeze(folder):
    arrays, _ = generate()
    io.save(folder / "held.json", META, arrays)


def score(b, y, raw):
    sign = 2 * y.astype(float) - 1
    margin = raw["scores"] * sign[:, None, None, :]
    original = b * sign
    hits = (raw["scores"] > 0) == y[:, None, None, :]
    fixed = np.repeat(y[:, ::2] == y[:, 1::2], 2, axis=1)
    old = (b > 0) == y
    # "Down" measures pulling an already adequate base score back below +2.
    # "Up" measures a previously weak score reaching +2.
    strong = original[:, None, None, :] >= 2

    def average(a):
        return a.mean(-1).tolist()

    def count(a):
        return a.sum(-1).tolist()

    return {
        "baseHits": count(old),
        "baseAdequate": count(original >= 2),
        "baseHinge": average(np.maximum(2 - original, 0) ** 2),
        "hits": count(hits),
        "invariant": count(hits & fixed[:, None, None, :]),
        "conflict": count(hits & ~fixed[:, None, None, :]),
        "lostCorrect": count(~hits & old[:, None, None, :]),
        "down": count(strong & (margin < 2)),
        "up": count(~strong & (margin >= 2)),
        "short": count(margin < 2),
        "hinge": average(np.maximum(2 - margin, 0) ** 2),
        "mse": average((2 - margin) ** 2),
        "l2": average(raw["norm"]),
    }


def report(folder, digest, verify):
    path = folder / "held.json"
    raw = io.load(path, digest)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Different registration")
    banks = inputs()
    b = np.stack([bank["base"] for bank, _ in banks])
    y = np.stack([labels for _, labels in banks])
    saved = {"seal": digest, **score(b, y, raw)}
    if not verify:
        return saved
    if json.loads((folder / "scores.json").read_text()) != saved:
        raise ValueError("Different report")
    regenerated, tests = generate()
    for key in ("scores", "norm"):
        np.testing.assert_allclose(regenerated[key], raw[key], atol=1e-5, rtol=1e-5)
    for i, j, k in np.ndindex(2, 3, 2):
        s = raw["scores"][i, j, k]
        target = np.where(y[i] > 0, 2.0, -2.0)
        err = (s - target) ** 2
        weak = np.where(y[i] > 0, s < 2, s > -2)
        np.testing.assert_allclose(saved["hinge"][i][j][k], err[weak].sum() / 16)
        np.testing.assert_allclose(saved["mse"][i][j][k], err.mean())
        assert saved["short"][i][j][k] == int(weak.sum())
        assert saved["hits"][i][j][k] == int(((s > 0) == y[i]).sum())
        assert (
            saved["short"][i][j][k]
            == 16
            - saved["baseAdequate"][i]
            + saved["down"][i][j][k]
            - saved["up"][i][j][k]
        )
    return {
        "seal": digest,
        "reproduced": True,
        "fits": len(tests),
        "maxKKT": max(r["kkt"] for r in tests),
        "maxOrthogonality": max(r["orthogonality"] for r in tests),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["freeze", "score", "verify"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("digest", nargs="?")
    a = parser.parse_args()
    if a.command == "freeze":
        freeze(a.folder)
    else:
        print(
            json.dumps(
                report(a.folder, a.digest, a.command == "verify"),
                allow_nan=False,
                sort_keys=True,
            )
        )

"""Pre-registered direction and length swaps on held training pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import TRAIN, design, targets

META = {
    "registration": "96eab87c4d52286cf826a18e5482080b34323a13",
    "training": "99f93d08be65ad2f120e49e1833ebc194eedac89bb6bb390c0a78e57b91966d7",
    "budget": "09608c0360319fcab62d32efb8f2a33072eddf73cf03fb9cb4be0b3a578abd1a",
    "response": "6bc414e0253d14f3edfd87022e0f68c2ee4616c2554af963034bbfb4ca4e6328",
    "trainingOnly": True,
    "features": ["plain", "drop"],
    "modes": ["own", "meanDirection", "otherDirection", "meanLength", "otherLength"],
}


def controls(step, h):
    if (
        step.shape != (2, 64, 4)
        or h.shape != (64,)
        or not np.isfinite(step).all()
        or not np.isfinite(h).all()
        or (h <= 0).any()
    ):
        raise ValueError("Expected 32 complete, finite source pairs")
    own = step.astype(float)
    radius = 0.05 * h.astype(float)[None, :, None]
    size = np.linalg.norm(own, axis=-1, keepdims=True)
    if (size > radius + 1e-9).any():
        raise ValueError("Invalid original budget")
    peer = np.arange(64) ^ 1

    def move(direction, amount):
        d = np.linalg.norm(direction, axis=-1, keepdims=True)
        if ((d == 0) & (amount > 0)).any():
            raise ValueError("Undefined direction")
        return direction * (amount / np.where(d > 0, d, 1))

    other = own[:, peer]
    average = move(0.5 * (own + other), size)
    reverse = move(other, size)
    balanced = move(own, np.minimum((size + size[:, peer]) * 0.5, radius))
    switched = move(own, np.minimum(size[:, peer], radius))
    result = np.stack([own, average, reverse, balanced, switched], axis=1)
    if (np.linalg.norm(result, axis=-1) > radius[:, None, :, 0] + 1e-9).any():
        raise ArithmeticError("Write exceeds a row limit")
    return result


def predict(raw, group, prior, source):
    if (
        group.shape != (64,)
        or group.dtype.kind not in "iu"
        or not np.array_equal(np.sort(group), np.repeat(np.arange(8), 8))
        or not np.array_equal(group[::2], group[1::2])
    ):
        raise ValueError("Expected complete paired groups")
    basis = prior["basis"]
    if basis.shape != (8, 4, raw["pre"].shape[1]):
        raise ValueError("Wrong writer dimensions")
    moves = controls(source["step"], raw["norm"])
    tangent = np.einsum("nd,nkd->nk", np.asarray(raw["pre"], float), basis[group])
    scores = np.asarray(raw["base"], float) + np.einsum("fmnd,nd->fmn", moves, tangent)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid tangent")
    return {"moves": moves, "scores": scores}


def evaluate(arrays, y, layout, base):
    if y.dtype != np.bool_ or y.shape != (64,) or layout.shape != (8, 4):
        raise ValueError("Invalid binary assignment")
    np.testing.assert_array_equal(np.sort(layout.ravel()), np.arange(32))
    ordered = np.argsort(layout.ravel())
    target = y.reshape(32, 2)[ordered].reshape(8, 2, 2, 2)
    np.testing.assert_array_equal(target[:, :, 0], target[:, :, 1])
    conflict = target[..., 0] != target[..., 1]
    np.testing.assert_array_equal(conflict.sum(1), 1)
    s = arrays["scores"].reshape(2, 5, 32, 2)[:, :, ordered].reshape(2, 5, 8, 2, 2, 2)
    guess = s > 0
    good = guess == target
    was = (base.reshape(32, 2)[ordered].reshape(8, 2, 2, 2) > 0) == target
    counts = good.sum(-1)
    hits = counts.sum((2, 3, 4))
    fixed = (good & ~was).sum((2, 3, 4, 5))
    lost = (~good & was).sum((2, 3, 4, 5))
    np.testing.assert_array_equal(hits, was.sum() + fixed - lost)

    def parts(values):
        return np.stack(
            [values[:, :, k].sum(-1) for k in (conflict, ~conflict)], axis=-1
        )

    by = parts(counts)
    both = parts(counts == 2)
    changed = parts(guess[..., 0] != guess[..., 1])
    np.testing.assert_array_equal(by.sum(-1), hits)
    np.testing.assert_array_equal(changed[..., 1], by[..., 1] - 2 * both[..., 1])
    # Signed direction contrasts and differences in length, by type.
    x = arrays["moves"][:, 0].reshape(2, 32, 2, 4)[:, ordered].reshape(2, 8, 2, 2, 2, 4)
    lengths = np.linalg.norm(x, axis=-1)
    den = lengths.prod(-1)
    cosine = (x[..., 0, :] * x[..., 1, :]).sum(-1) / np.where(den > 0, den, 1)
    cosine = np.where((lengths == 0).all(-1), 1.0, cosine)

    def means(v):
        return np.stack(
            [v[:, k].mean(1) for k in (conflict, ~conflict)], axis=-1
        ).tolist()

    gate = (
        (hits[:, 0, None] > hits[:, 1:3])
        & (both[:, 0, None, 0] > both[:, 1:3, 0])
        & (by[:, 0, None, 1] >= by[:, 1:3, 1])
    ).all(1)
    return {
        "trainingOnly": True,
        "modes": META["modes"],
        "features": META["features"],
        "base": int(was.sum()),
        "hits": hits.tolist(),
        "byType": by.tolist(),
        "both": both.tolist(),
        "changed": changed.tolist(),
        "corrected": fixed.tolist(),
        "harmed": lost.tolist(),
        "languages": good.sum((2, 3, 5)).tolist(),
        "situations": good.sum((3, 4, 5)).tolist(),
        "cosine": means(cosine),
        "lengthDifference": means(abs(lengths[..., 0] - lengths[..., 1])),
        "consistent": gate.tolist(),
        "primary": bool(gate[1]),
    }


def run(command, folder, digest=None):
    raw = io.load(folder / "train.json", META["training"])
    prior = io.load(folder / "budget.json", META["budget"])
    source = io.load(folder / "response.json", META["response"])
    layout = design(TRAIN)[1]
    group = np.repeat(layout.ravel() // 4, 2)
    path = folder / "orient.json"
    if command == "freeze":
        io.save(
            path,
            META,
            predict(raw, group, {"basis": prior["basis"]}, {"step": source["step"]}),
        )
        return
    if command != "verify" or not digest:
        raise ValueError("Expected sealed movement archive")
    from rtm_repair_memodaydory_orientcheck import verify

    arrays = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Wrong source files")
    audit = verify(raw, group, prior, source, arrays)
    if not audit["reproduced"]:
        raise ArithmeticError("Failed independent check")
    y = targets(TRAIN)[0].ravel()
    return {
        "seal": digest,
        "audit": audit,
        "result": evaluate(arrays, y, layout, raw["base"]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("seal", nargs="?")
    a = p.parse_args()
    output = run(a.command, a.folder, a.seal)
    if output is not None:
        print(json.dumps(output, sort_keys=True, allow_nan=False))

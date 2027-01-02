"""Compare two stored addresses and margin writers at identical norms and budgets."""

import argparse
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_cone import EPOCH, load_inputs

REG = "444d4a810c967257272c104a1bbce57224c77d97"
JITTER = np.array([(0, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)])
ARMS = (
    "rawBase",
    "rawCenter",
    "rawRobust",
    "polarBase",
    "polarCenter",
    "polarRobust",
    "direct",
)
META = {
    "registration": REG,
    "epoch": EPOCH,
    "synthetic": True,
    "arms": list(ARMS),
    "jittersInPiOver32": JITTER.tolist(),
    "scores": "arm, jitter, row, A/B",
    "edits": ["rawCenter", "rawRobust", "polarCenter", "polarRobust"],
    "axes": "raw vs left polar factor, row, address, coordinate",
    "stages": "current policy relative sign on clean, corrupted, repaired, withdrawn metadata",
}


def grid():
    signs = (-1, 1)
    return np.array(
        list(
            product(signs, signs, (0,), signs, range(3), range(3), (0, 2, 5), range(8))
        ),
        np.int64,
    )


def addresses(rows):
    raw = np.zeros((len(rows), 2, 2))
    raw[:, 0, 0] = 1
    r = np.array([0.25, 0.75, 15 / 16])[rows[:, 4]]
    raw[:, 1, 0] = r
    raw[:, 1, 1] = np.sqrt(1 - r * r)
    return raw


def polar(raw):
    # Closed form of the positive-determinant orthogonal polar factor in 2D.
    a = raw[:, 0, 0] + raw[:, 1, 1]
    b = raw[:, 1, 0] - raw[:, 0, 1]
    norm = np.hypot(a, b)
    if np.any(norm < 1e-10) or np.any(
        raw[:, 0, 0] * raw[:, 1, 1] <= raw[:, 0, 1] * raw[:, 1, 0]
    ):
        raise ValueError("Need two ordered non-collinear addresses")
    out = np.empty_like(raw)
    out[:, 0, 0] = out[:, 1, 1] = a / norm
    out[:, 1, 0] = b / norm
    out[:, 0, 1] = -out[:, 1, 0]
    return out


def initialize(rows, axes):
    height = (rows[:, 5] + 1) / 64
    v = np.linalg.solve(axes, rows[:, :2, None])[..., 0]
    first = v * (np.sqrt(2) * height / np.linalg.norm(v, axis=-1))[..., None]
    second = np.zeros_like(first)
    second[..., 0] = 1
    return np.stack([first, second], -1)


def evolve(rows, state):
    s = state.copy()
    for t in range(5):
        use = rows[:, 6] > t
        phi = (2 * rows[use, 7] + 1 + 2 * t) * np.pi / 16
        k = np.stack([np.cos(phi), np.sin(phi)], 1)[:, :, None] / np.sqrt(1.000001)
        s[:, use] = 0.98 * (s[:, use] - 0.5 * k @ (k.transpose(0, 2, 1) @ s[:, use]))
    return s


def rotate(axes, ticks):
    theta = np.asarray(ticks) * np.pi / 32
    c, s = np.cos(theta), np.sin(theta)
    x, y = axes[..., 0], axes[..., 1]
    return np.stack([x * c - y * s, y * c + x * s], -1)


def solve(normals, initial):
    """Only the empty, one or two independent active constraints are needed."""
    rhs = 0.0005 - (normals @ initial[:, :, None])[..., 0]
    singles = normals * (rhs / (normals**2).sum(-1))[:, :, None]
    options = [np.zeros_like(singles[:, :1]), singles]
    for i, j in combinations(range(normals.shape[1]), 2):
        z = np.linalg.solve(normals[:, [i, j]], rhs[:, [i, j], None])
        options.append(z.transpose(0, 2, 1))
    choices = np.concatenate(options, axis=1)
    valid = (normals @ choices.transpose(0, 2, 1) >= rhs[:, :, None] - 1e-14).all(
        axis=1
    )
    if not valid.any(1).all():
        raise ArithmeticError("Address margin is inconsistent")
    best = np.where(valid, np.linalg.norm(choices, axis=2), np.inf).argmin(1)
    return choices[np.arange(len(best)), best]


def read(matrix, column):
    return (matrix @ column[..., None])[..., 0] / np.sqrt(2.000002)


def freeze(epoch):
    rows = grid()
    raw = addresses(rows)
    axes = np.stack([raw, polar(raw)])
    initial = initialize(rows, axes)
    state = evolve(rows, initial)
    cap = 0.05 * np.minimum(
        0.98 ** rows[:, 6], np.linalg.norm(state, axis=(2, 3)).min(0)
    )
    goal = rows[:, [3, 1]]
    actual = []
    possible = []
    scores = []
    restored = []
    for q, s in zip(axes, state, strict=True):
        nominal = q * goal[..., None]
        center = solve(nominal, s[:, :, 0])
        robust = solve(
            np.concatenate([rotate(nominal, d) for d in (-1, 1)], axis=1), s[:, :, 0]
        )
        central, guarded = np.linalg.norm([center, robust], axis=2) <= cap + 1e-12
        first = np.where(central[:, None], center, 0.0)
        second = np.where(guarded[:, None], robust, first)
        possible.extend([central, guarded])
        # Jitter is applied only after both edits have been chosen.
        query = rotate(q[None], JITTER[:, None, :])
        scores.append(read(query, s[:, :, 0]))
        for z in (first, second):
            actual.append(z)
            changed = s[:, :, 0] + z
            scores.append(read(query, changed))
            restored.append(read(query, changed - z))
    scores.append(np.broadcast_to(goal, (len(JITTER), *goal.shape)).astype(float))
    stages = [epoch[k][3] for k in ("decision", "corrupted", "repaired", "rollback")]
    return {
        "rows": rows,
        "axes": axes,
        "state": state,
        "cap": cap,
        "possible": np.stack(possible),
        "z": np.stack(actual),
        "scores": np.stack(scores),
        "restored": np.stack(restored),
        "stages": np.stack(stages),
    }


def audit(raw, epoch):
    from rtm_repair_memodaydory_framecheck import verify

    report = verify(raw)
    if not report["reproduced"]:
        raise ArithmeticError("Independent geometry failed")
    np.testing.assert_array_equal(
        raw["stages"],
        np.stack(
            [epoch[k][3] for k in ("decision", "corrupted", "repaired", "rollback")]
        ),
        strict=True,
    )
    np.testing.assert_array_equal(raw["stages"][:2], raw["stages"][2:])
    return report


def run(command, folder, digest=None):
    path = folder / "frame.json"
    epoch = load_inputs()
    if command == "freeze":
        io.save(path, META, freeze(epoch))
        return
    if command != "verify" or not digest:
        raise ValueError("Need the sealed prediction hash")
    raw = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Changed registration")
    report = audit(raw, epoch)
    from rtm_repair_memodaydory_framegrade import grade

    return {"seal": digest, "audit": report, "result": grade(raw, epoch)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    a = p.parse_args()
    result = run(a.command, a.folder, a.digest)
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False))

"""A synthetic same-probe control for edits to paired Dory states."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io

REG = "fa01d63d12c9c9d08b0bd1f6ffff7b6671ae8c2d"
KINDS = ("difference", "shared", "relation", "unequal")
META = {
    "registration": REG,
    "writes": list(KINDS),
    "basis": ["standard", "hadamard"],
    "grid": 64,
    "scores": ["before", "after", "scalar"],
    "epsilon": 2**-10,
}


def inputs(dtype):
    h = np.array([[1, 1], [1, -1]], dtype=dtype)
    yield np.eye(4, dtype=dtype)
    yield np.kron(h, h) / 2


def grid(basis):
    p, e, f, q = basis.T
    points = np.stack([k * v for v in (p, e, f, p + e) for k in (0.5, 2.0)])
    rows = np.stack([np.repeat(points, 8, axis=0), np.tile(points, (8, 1))], 1)
    a, b = rows[:, 0], rows[:, 1]
    length = np.linalg.norm(rows, axis=-1)
    limit = 0.05 * length.min(1)
    diff = (a - b) / 2
    size = np.linalg.norm(diff, axis=1)
    change = diff * np.minimum(1, limit / np.where(size > 0, size, 1))[:, None]
    contrast = a / length[:, 0, None] - b / length[:, 1, None]
    record = (contrast @ e)[:, None] * (p + q) / 64
    proposals = np.stack(
        [
            np.stack([change, -change], 1),
            np.broadcast_to(np.stack([p + q, p - q]) / 64, rows.shape),
            np.stack([record, -record], 1),
            np.broadcast_to(np.stack([p + q, e + q]) / 128, rows.shape),
        ]
    )
    return rows, proposals


def _capture(basis):
    import torch
    from rtm_repair_memodaydory_mirror_model import reflect

    state, step = grid(basis)
    p, _, _, q = torch.from_numpy(basis.T)
    x = torch.from_numpy(state).repeat(len(KINDS), 1, 1).reshape(-1, 4)
    u = torch.from_numpy(step).reshape(-1, 4)
    v, rank = reflect(x, u, p)
    restored, rank2 = reflect(x, v, p)
    peer = torch.arange(len(x)) ^ 1
    reverse, rank3 = reflect(x[peer], u[peer], p)
    if not torch.equal(rank, rank2) or not torch.equal(rank, rank3):
        raise ArithmeticError("Inconsistent rank on the registered grid")

    z = x + torch.stack([u, v])
    eps = META["epsilon"]

    def read(h):
        return (h @ p) / torch.sqrt(h.square().mean(-1) + eps)

    mixed = z + 2 * (z @ q)[..., None] * p
    a = z @ p
    t = 2 * (z @ q)
    norm2 = z.square().sum(-1) + t * (2 * a + t)
    scalar = (a + t) / torch.sqrt(norm2 / 4 + eps)
    scores = torch.stack([read(z), read(mixed), scalar])

    def unpack(t):
        return t.numpy().reshape(step.shape)

    return {
        "state": state,
        "step": step,
        "reflection": unpack(v),
        "restored": unpack(restored),
        "swap": unpack(reverse[peer]),
        "rank": rank.numpy().reshape(4, 64),
        "score": scores.numpy().reshape(3, 2, 4, 64, 2),
    }


def capture(folder):
    arrays = {}
    for dtype in (np.float32, np.float64):
        blocks = [_capture(b) for b in inputs(dtype)]
        for key in blocks[0]:
            arrays[dtype.__name__ + "_" + key] = np.stack([b[key] for b in blocks])
    io.save(folder / "mirror.json", META, arrays)


def _max(a):
    return float(abs(a).max())


def _check(basis, block):
    from rtm_repair_memodaydory_mirror_check import verify

    state, step = grid(basis)
    v, rank = block["reflection"], block["rank"]
    tol = 1e-5 if basis.dtype == np.float32 else 1e-12
    for key, shape in (
        ("state", state.shape),
        ("step", step.shape),
        ("reflection", step.shape),
        ("restored", step.shape),
        ("swap", step.shape),
        ("rank", (4, 64)),
        ("score", (3, 2, 4, 64, 2)),
    ):
        a = block[key]
        if (
            a.shape != shape
            or a.dtype != (np.int64 if key == "rank" else basis.dtype)
            or not np.isfinite(a).all()
        ):
            raise ValueError("Bad capture shape or precision")
    np.testing.assert_array_equal(block["state"], state)
    np.testing.assert_array_equal(block["step"], step)
    p, _, _, q = basis.T
    for k in range(4):
        if not verify(
            state.reshape(-1, 4),
            step[k].reshape(-1, 4),
            p,
            v[k].reshape(-1, 4),
            rank[k],
        ):
            raise ValueError("Independent reflection check failed")
    u = np.stack([step, v]).astype(float)
    x = state.astype(float)
    z = x + u
    p, q = p.astype(float), q.astype(float)
    # Independent matrix form, in double precision, checked against both paths.
    matrix = np.eye(4) + 2 * np.outer(p, q)

    def read(h):
        return (h @ p) / np.sqrt((h * h).sum(-1) / 4 + META["epsilon"])

    before, after, direct = block["score"].astype(float)
    reference = read(z @ matrix.T)
    gram = z @ z.swapaxes(-1, -2)
    sizes = np.linalg.norm(u, axis=-1)
    limit = 0.05 * np.linalg.norm(x, axis=-1).min(-1)
    if (sizes > limit[None, None, :, None] + tol).any():
        raise ValueError("Write outside the cap")
    errors = {
        "restore": _max(block["restored"] - step),
        "swap": _max(block["swap"] - v),
        "inPlane": _max(v[0] - step[0]),
        "stepLength": _max(sizes[0] - sizes[1]),
        "stateLength": _max(np.diff(np.linalg.norm(z, axis=-1), axis=0)),
        "gram": _max(gram[0] - gram[1]),
        "initial": _max(before[0] - before[1]),
        "read": _max(before - read(z)),
        "mix": _max(after - reference),
        "direct": _max(after - direct),
    }
    if max(errors.values()) > tol:
        raise ArithmeticError(errors)
    return errors


def audit(folder, seal):
    path = folder / "mirror.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Wrong reflection archive")
    keys = ("state", "step", "reflection", "restored", "swap", "rank", "score")
    if set(raw) != {name + "_" + k for name in ("float32", "float64") for k in keys}:
        raise ValueError("Wrong capture schema")
    result = {"registration": REG, "seal": seal}
    for dtype in (np.float32, np.float64):
        data = {k: raw[dtype.__name__ + "_" + k] for k in keys}
        if any(x.shape[:1] != (2,) for x in data.values()):
            raise ValueError("Wrong basis count")
        checks = [
            _check(b, {k: a[i] for k, a in data.items()})
            for i, b in enumerate(inputs(dtype))
        ]
        maximum = {k: max(c[k] for c in checks) for k in checks[0]}
        arms = {}
        for j, name in enumerate(KINDS):
            step = data["step"][:, j].astype(float)
            distance = np.linalg.norm(step - data["reflection"][:, j], axis=-1)
            norm = np.linalg.norm(step, axis=-1)
            fraction = distance[norm > 0] / (2 * norm[norm > 0])
            pre, mixed, scalar = data["score"].transpose(1, 2, 0, 3, 4, 5)[:, :, :, j]
            flips = (mixed[0] > 0) != (mixed[1] > 0)
            reliable = flips & (abs(mixed).min(axis=0) > 1e-5)
            arms[name] = {
                "pairs": int(flips.size // 2),
                "changedPairs": int((distance > 1e-5).any(-1).sum()),
                "meanDistance": float(distance.mean()),
                "maxDistance": float(distance.max()),
                "nonzeroSteps": int((norm > 0).sum()),
                "relativeOutsideMean": float(fraction.mean()),
                "initialFlips": int(((pre[0] > 0) != (pre[1] > 0)).sum()),
                "mixedFlips": int(flips.sum()),
                "strictFlips": int(reliable.sum()),
                "bothStrictPairs": int(reliable.all(-1).sum()),
                "directDisagreement": int(((scalar > 0) != (mixed > 0)).sum()),
            }
        if not arms["shared"]["bothStrictPairs"]:
            raise ArithmeticError("Missing nonzero paired reversal")
        result[dtype.__name__] = {
            "maxError": maximum,
            "arms": arms,
            "rankCounts": np.bincount(data["rank"].reshape(-1), minlength=4).tolist(),
        }
    result["verified"] = True
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="mode", required=True)
    for k in ("capture", "audit"):
        parser = sub.add_parser(k)
        parser.add_argument("folder", type=Path)
        if k == "audit":
            parser.add_argument("seal")
    args = p.parse_args()
    if args.mode == "capture":
        capture(args.folder)
    else:
        print(
            json.dumps(audit(args.folder, args.seal), sort_keys=True, allow_nan=False)
        )

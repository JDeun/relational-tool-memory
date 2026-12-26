"""R7491. Lock paired movement, padded controls, direct answers and repair states."""

import numpy as np
import rtm_repair_memopos_data as src
from rtm_repair_memobind_policy import choose, gap

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7491, "policy")
METHODS = (
    "position delta",
    "off",
    "padded delta",
    "cosine",
    "position cosine",
    "prewrite",
    "external delta",
    "position full",
    "wrong first",
    "omit first",
    "restored",
    "individual",
    "common",
    "wrong probe",
    "both wrong",
    "first alone",
)


def direct(phi):
    if phi.ndim != 4 or phi.shape[1:3] != (3, 2) or not np.isfinite(phi).all():
        raise ValueError("Invalid geometry")
    delta = phi[:, 2, 0] - phi[:, 2, 1]
    return (phi[:, :2] * delta[:, None, None, :]).sum(-1).mean(1)


def read(r, cos, aug, collisions, old_collisions):
    x = r["logits"]
    if (
        r["scaledLogits"].shape != (2, 1024, 2)
        or x.shape != (13, 2, 1024, 2)
        or not np.array_equal(x[0, 0], x[0, 1])
        or r["native"].shape != (1024, 2)
        or not all(np.isfinite(t).all() for t in r.values())
    ):
        raise ValueError("Unpaired baseline")
    if (
        len(set(r["parameters"])) != 1
        or r["parameters"].shape != (4,)
        or r["seconds"].shape != (4,)
    ):
        raise ValueError("Changed readers")
    stats = np.array(
        [
            r["trainError"].max(),
            r["replayError"].max(),
            np.max(abs(x[0, 0] - r["native"])),
            np.max(abs(x[7] - x[1])),
        ]
    )
    if (stats > np.array([0.003, 0.003, 0.003, 1e-5])).any():
        raise ValueError("Failed replay")
    # A collision gives the same structural vector for the two choices.
    if not all(
        np.array_equal(
            x[k].reshape(2, 32, -1)[:, collisions],
            x[0].reshape(2, 32, -1)[:, collisions],
        )
        for k in (1, 3)
    ):
        raise ValueError("Spurious write on an exact feature collision")
    if not all(
        np.array_equal(
            y.reshape(2, 32, -1)[:, old_collisions],
            x[0].reshape(2, 32, -1)[:, old_collisions],
        )
        for y in (x[2], r["scaledLogits"])
    ):
        raise ValueError("Spurious control write on identical old features")
    a = gap(x.reshape(13, 2, 32, 2, 2, 2, 2, 2, 2)).transpose(0, 2, 3, 4, 5, 6, 1)
    off = a[0]
    both = [
        np.broadcast_to(k[:, None, None, None, None, :], off.shape) for k in (cos, aug)
    ]
    val = np.stack(
        [
            a[1] - off,
            off,
            a[2] - off,
            *both,
            a[4],
            a[3] - off,
            a[1],
            *(a[j] - off for j in range(5, 13)),
        ],
        axis=-1,
    )
    if not np.array_equal(choose(val[..., 0]), choose(val[..., 10])):
        raise ValueError("Restoration moved a vote")
    return val, stats


def policy(d, raw):
    if (
        len(raw) != 2
        or not np.array_equal(d["display"], src.ROWS)
        or not np.array_equal(d["styles"], np.arange(32) % 16)
    ):
        raise ValueError("Unexpected display or grouping")
    gate = d["gate"]
    if gate.shape != (2, 32, 2, 2, 2) or gate.dtype.kind != "b":
        raise ValueError("Changed assignment")
    phi = (d["oldPhi"], d["testPhi"])
    cos, aug = map(direct, phi)
    blocked = np.stack([(v[:, 2, 0] == v[:, 2, 1]).all(-1) for v in phi])
    data = [read(r, cos, aug, blocked[1], blocked[0]) for r in raw]
    values, stats = (np.stack(v) for v in zip(*data, strict=True))
    paths = choose(values)
    votes = np.where(gate[..., None, None, None], paths, paths[..., 1:2])
    scaled = np.stack(
        [
            gap(
                (r["scaledLogits"].astype(float) - r["logits"][0]).reshape(
                    2, 32, 2, 2, 2, 2, 2, 2
                )
            ).transpose(1, 2, 3, 4, 5, 0)
            for r in raw
        ]
    )
    known = [d["knownOld"], d["knownNew"]]
    return {
        "scaled": choose(scaled),
        "paths": paths,
        "votes": votes,
        "margin": values,
        "stats": stats,
        "collisions": blocked,
        "methods": np.asarray(METHODS),
        "knownDistance": np.stack(
            [np.linalg.norm(t[:, 2, 0] - t[:, 2, 1], axis=1) for t in known]
        ),
        "knownGap": np.stack([direct(t) for t in known]),
    }


def report():
    d = io.load(src.DEST, PINS[7488])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7489)]
    return {
        "run": 7491,
        "registration": REG,
        "sources": [PINS[n] for n in (7488, 7489, 7490)],
        "layout": "Pre-gate and conditional votes by model, pair, language, function alias, requested alias, slip, world and method. Collision diagnostics for earlier cases are separate.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())

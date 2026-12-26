"""R7498. Finite-panel limits for switching between fixed readouts."""

import numpy as np
import rtm_repair_memolimit_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7498, "score")
LOCK = "c5dcba5cd01e1c6fded03a3dcac50bd39164cbeb6399d552d7dea69adbc0e370"
COMMIT = "a8fd84fce0e964ef8aa2e9d200cd61b890f6b1aa"


def summarize(a, key, cert):
    # Half credit for a tie. The oracle may see the target when choosing each row.
    n = a.shape[1]
    credit = (1 + a * key[..., None]) / 2
    distance = abs(a[..., 0] - a[..., 1]).mean(1) / 2
    best = np.stack([credit[..., :k].max(-1) for k in (2, 3)], -1)
    oracle = (best - credit[..., :1]).mean(1)
    differing = a[..., 0] != a[..., 1]
    if (differing & cert).any() or (oracle[:, 0] > distance).any():
        raise ValueError("Exceeded a deterministic bound")
    return {
        "accuracy": credit.mean(1),
        "distance": distance,
        "oracleGain": oracle,
        "certified": cert.sum(1),
        "different": differing.sum(1),
        "size": np.full(len(a), n),
    }


def evaluate(z):
    a, c, g = z["choice"], z["certified"], z["gate"]
    if (
        a.shape != (2, 32, 2, 2, 2, 2, 2, 4)
        or a.dtype.kind != "i"
        or not np.isin(a, (-1, 0, 1)).all()
        or c.shape != a.shape[:-1]
        or g.shape != a.shape[:-3]
        or c.dtype.kind != "b"
        or g.dtype.kind != "b"
    ):
        raise ValueError("Invalid votes")
    same = np.eye(2, dtype=bool)
    key = np.where(
        same[:, :, None, None], np.array([1, -1]), np.array([1, -1])[:, None]
    )
    gate = g[..., None, None]
    both = summarize(
        np.where(gate[..., None], a[..., :3], a[..., 3:]).reshape(2, 1024, 3),
        np.tile(key.ravel(), 64)[None],
        (c | ~gate).reshape(2, 1024),
    )
    take = np.tile(np.repeat(same.ravel(), 4), 64)
    fun = summarize(
        a[..., :3].reshape(2, 1024, 3)[:, take],
        np.tile([1, -1], 256)[None],
        c.reshape(2, 1024)[:, take],
    )
    out = {k: np.stack([both[k], fun[k]], 1) for k in both}
    out["ceiling"] = out["distance"][:, 0] < 0.02
    return out


def report():
    if PINS[7497] != LOCK:
        raise ValueError("Unfrozen readouts")
    return {
        "run": 7498,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, conditional 1024 or known function 512. Distance bounds gain over prewrite. Oracle gain allows selecting between two or all three readouts.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())

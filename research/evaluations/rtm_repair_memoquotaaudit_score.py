"""R8078. Score frozen decisions on matched transport sequences."""

import numpy as np
import rtm_repair_memoquotaaudit_policy as p

io, PINS = p.io, p.PINS
LOCK = "1cef50762ed1a91d0749974c6029ed1b026eca61a6730a3d28fd82f683d5a69b"
COMMIT = "bd4a1537f6cc1eba4e94f0468cd478ed31928113"
DEST = p.file(8078, "score")


def contrast(stream):
    n = len(stream)
    base = stream[:, 5, :2, None]
    rivals = np.concatenate(
        [
            stream[:, :3, :2].transpose(0, 2, 1),
            np.broadcast_to(stream[:, None, [5, 4], 2], (n, 2, 2)),
        ],
        axis=2,
    )
    differences = base - rivals
    delta = differences.mean(0)
    draws = np.random.default_rng(807702).integers(n, size=(4096, n))
    means = differences[draws].mean(1)
    interval = np.moveaxis(np.quantile(means, [0.025, 0.975], axis=0), 0, -1)
    good = (delta >= 0.02) & (interval[..., 0] > 0)
    return {
        "differences": differences,
        "delta": delta,
        "interval": interval,
        "pass": good[:, :2].all(-1) & (delta[:, 2] >= 0),
        "internal": good[:, 3:].all(-1),
    }


def score(x, truth, d):
    public = x["public"]
    mode = truth["mode"]
    n, ticks, rows = mode.shape
    if x["actions"].shape != (n, ticks, rows, 6, 3, 2):
        raise ValueError("Not all six policies and readers")
    transport, preferred, marker, past = np.moveaxis(public[..., :4], -1, 0)
    index = (
        np.ravel_multi_index(
            (transport, preferred, marker, past, mode), (2, 2, 2, 2, 4)
        )
        + 64
    )
    for key, b in (
        ("transport", d["transport"][index] == "mcp"),
        ("preferred", d["preferred"][index] == "slate"),
        ("reliability", d["reliability"][index]),
        ("past", d["past"][index]),
        ("current", d["current"][index]),
        ("probe", d["probe"][index]),
    ):
        np.testing.assert_array_equal(
            b,
            public[
                ...,
                (
                    "transport",
                    "preferred",
                    "reliability",
                    "past",
                    "current",
                    "probe",
                ).index(key),
            ],
        )
    np.testing.assert_array_equal(d["mode"][index], mode)
    y = x["actions"]
    correct = (y == d["target"][index][..., None, None, :]).all(-1)
    approved = d["allowed"][index[..., None, None], y[..., 0], y[..., 1] - 1]
    stream = correct.mean((1, 2))
    changed = np.diff(truth["state"], axis=1) != 0
    flag = changed[
        np.arange(n)[:, None, None],
        np.arange(ticks - 1)[None, :, None],
        transport[:, 1:],
    ]
    if len(np.unique(flag)) < 2 or len(np.unique(truth["kind"])) < 2:
        raise ValueError("Missing a diagnostic subgroup")
    return {
        "correct": correct,
        "approved": approved,
        "accuracy": stream.mean(0),
        "approval": approved.mean((0, 1, 2)),
        "byKind": np.stack([stream[truth["kind"] == k].mean(0) for k in range(2)]),
        "byChange": np.stack([correct[:, 1:][flag == k].mean(0) for k in range(2)]),
        "usage": np.stack(
            [(x["choices"] == z).mean((0, 1, 2)) for z in (-1, 0, 1)], axis=-1
        ),
        **contrast(stream),
    }


def report():
    if PINS[8077] != LOCK:
        raise ValueError("Unsealed actions")
    x = io.load(p.DEST, LOCK)
    truth = p.build(p.SEED)
    for k in ("public", "audit"):
        np.testing.assert_array_equal(truth.pop(k), x[k])
    d = io.load(p.base.DEST, PINS[8062])
    meta = {
        "run": 8078,
        "registration": p.REG,
        "sources": [PINS[8062], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "readers": p.READERS,
        "layout": "Kind shared then independent. ByChange excludes initial block. Usage counts inversion, abstention, trust. Paired contrasts subtract trust, ignore, local, margin direct and hard Bayesian direct from margin by model. Percentile intervals resample streams.",
    }
    return meta, {**truth, **score(x, truth, d)}


if __name__ == "__main__":
    io.save(DEST, *report())

"""R8246. Measure first-token interference and retained task accuracy jointly."""

import numpy as np
import rtm_repair_memowritescope_policy as p

io, PINS = p.io, p.PINS
LOCK = "6629fd83144b75ea8d5cd8f97372077f4897c1a1342f826bb857aa9a80ca018c"
COMMIT = "e1038d36f7c229cdc4f389cf13324f5a2d58b078"
DEST = p.file(8246, "score")


def compare(allow, top, kl, paths, target, keep, group):
    if (
        allow.shape != (2, 1144)
        or allow.dtype.kind != "b"
        or paths.shape != (2, 128, 8, 3)
        or paths.dtype.kind != "b"
    ):
        raise ValueError("Invalid write decisions")
    if kl.shape != (2, 120) or (kl < 0).any() or not np.isfinite(kl).all():
        raise ValueError("Invalid KL divergence")
    retained = allow[:, :1024].reshape(2, 128, 8)[keep].reshape(2, 896).sum(1)
    correct = ((paths == target[None, :, :, None]) & keep[..., None]).sum(2) == 7
    counts = correct.sum(1)
    lost = (correct[..., 1] & ~correct[..., 0]).sum(1)
    delta = (counts[:, 0] - counts[:, 2]) / 128
    by_group = np.stack([correct[:, group == i].sum(1) for i in range(16)])
    draws = np.random.default_rng(824504).integers(8, size=(4096, 2, 8))
    draws[:, 1] += 8
    weight = np.zeros((4096, 16))
    np.add.at(weight, (np.arange(4096)[:, None], draws.reshape(4096, -1)), 1)
    ci = np.quantile(
        weight @ (by_group[..., 0] - by_group[..., 2]) / 128, [0.025, 0.975], axis=0
    ).T
    active = allow[:, 1024:]
    changes = ((top[..., 0] != top[..., 1]) & active).sum(1)
    divergence = (kl * active).sum(1) / 120
    kept = (retained >= 888) & (lost == 0) & (delta >= 8 / 128) & (ci[:, 0] > 0)
    stable = (changes <= 1) & (divergence <= 0.01)
    before = kl.mean(1)
    return {
        "retained": retained,
        "generalAllowed": active.sum(1),
        "counts": counts,
        "lost": lost,
        "delta": delta,
        "interval": ci,
        "changes": changes,
        "meanKL": divergence,
        "useful": kept,
        "preserved": stable,
        "improved": kept & stable & (before > 0) & (divergence <= before * 0.5),
    }


def report():
    if PINS.get(8245) != LOCK:
        raise ValueError("Missing frozen gate")
    h = io.load(p.DEST, LOCK)
    original = io.load(p.p.file(8242, "policy"), PINS[8242])
    z = io.load(p.p.previous.file(8234, "score"), PINS[8234])
    paths = h["paths"][np.arange(2)[:, None], np.arange(128), z["reply"]]
    return {
        "run": 8246,
        "registration": p.REG,
        "sources": [PINS[8234], PINS[8242], LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Offline routing only. KL includes skipped prompts, with zero contribution. Pairwise intervals over wording families.",
    }, compare(
        h["allow"],
        original["top"],
        original["kl"],
        paths,
        z["target"],
        z["keep"],
        z["group"],
    )


if __name__ == "__main__":
    io.save(DEST, *report())

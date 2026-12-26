"""R8303. Check which roles change and how much is due to the supervision."""

import numpy as np
import rtm_repair_memobindablate_policy as p

io, PINS = p.io, p.PINS
LOCK = "ab2b0f2cf138658a64d4326b95e186443e6de7bd50942cff68050dca1c8f68a1"
COMMIT = "77e0493983b19dd68595df2c33eede915e19c9e1"
DEST = p.file(8303, "score")


def metrics(allow, scores, ix, template, lang):
    pair = allow[ix[:, :, 1]] & ~allow[ix[:, :, 0]]
    counts = pair.sum((0, 1))
    diff = pair[..., :1].astype(int) - pair[..., 1:4]
    group = np.stack([diff[template == k].sum((0, 1)) for k in range(12)])
    size = 2 * np.bincount(template)
    draws = np.random.default_rng(830204).integers(12, size=(4096, 12))
    stat = group[draws].sum(1) / size[draws].sum(1)[:, None]
    ci = np.quantile(stat, [0.025, 0.975], axis=0).T
    delta = diff.mean((0, 1))
    _, o, y = np.indices(ix.shape)
    errors = (scores[ix] > 0) != np.stack((o == 0, (o ^ y) == 1), axis=-1)
    code = errors[..., 0].astype(int) + 2 * errors[..., 1]
    return {
        "pairs": counts,
        "bothOrders": pair.all(1).sum(0),
        "delta": delta,
        "interval": ci,
        "improved": np.asarray(((delta >= 0.02) & (ci[:, 0] > 0)).all()),
        "byLanguage": np.stack([pair[lang == i].sum((0, 1)) for i in range(2)]),
        "errors": np.bincount(code.ravel(), minlength=4),
    }


def report():
    if LOCK != PINS.get(8302):
        raise ValueError("Missing frozen predictions")
    a = io.load(p.DEST, LOCK)
    base = io.load(p.h.DEST, PINS[8296])
    z = io.load(p.p.file(8297, "score"), PINS[8297])
    rows = [
        metrics(a["allow"][j], base["roles"][j], z["ix"], z["template"], z["language"])
        for j in range(2)
    ]
    return {
        "run": 8303,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8296, 8297, 8302)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Pairs, all four combinations and role errors. Error bins: neither incorrect, first subject incorrect, first permission incorrect, both incorrect.",
    }, p.h.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())

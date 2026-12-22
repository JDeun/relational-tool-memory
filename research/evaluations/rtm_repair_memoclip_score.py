"""R7588. Conditional disturbance of ordinary prompts and cost on genuine tools."""

import numpy as np
import rtm_repair_memoclip_policy as p
from rtm_repair_memoaudit_score import DEN, integrate

io, PINS, src = p.io, p.PINS, p.src
DEST = p.file(7588, "score")
LOCK = "ed7325cc9aac947a89d74c9b6e83e23ff65c3749a82059d678760edbf8dc6217"
COMMIT = "3c08746d6d71203f423f4bdb1f74cdd156ea539b"


def evaluate(z, raw):
    x = z["paths"]
    if (
        x.shape != (2, 32, 8, 2, 2, 3, 4)
        or x.dtype.kind != "i"
        or not np.isin(x, (-1, 0, 1)).all()
        or not np.array_equal(z["methods"], p.METHODS)
        or not np.array_equal(z["rates"], p.prior.RATES)
    ):
        raise ValueError("Changed clip plan")
    points = integrate(np.tile(x, 2), z["rates"])[0][..., :4].sum((1, 2))
    expected = points / (256 * DEN)
    cost = points[..., ::2] - points[..., 1::2]
    tv, kl = [np.stack([r[k].sum(-1) for r in raw]) for k in ("tvBlocks", "klBlocks")]
    if (
        tv.shape != (2, 3, 3, 24)
        or kl.shape != tv.shape
        or tv.min() < 0
        or tv.max() > 1
        or kl.min() < -1e-10
        or not np.isfinite(tv).all()
        or not np.isfinite(kl).all()
        or max(r["stressNativeError"].max() for r in raw) > 0.003
    ):
        raise ValueError("Invalid stress trace")
    diff = np.stack([r["alteredIds"] != r["baseIds"] for r in raw])
    flips = diff.sum((2, 3))
    avg = tv.mean((2, 3))
    ok = (
        (avg[:, 2] <= 0.01 + 1e-12)
        & (2 * avg[:, 2] <= avg[:, 1] + 1e-12)
        & (flips[:, 2] <= 1)
        & (cost <= 256 * DEN // 200).all((1, 2))
    )
    return {
        "expected": expected,
        "loss": cost / (256 * DEN),
        "tv": avg,
        "kl": kl.mean((2, 3)),
        "flips": flips,
        "protected": ok,
        "perPromptTV": tv,
        "perPromptKL": kl,
        "changed": diff,
    }


def report():
    if LOCK != PINS[7587]:
        raise ValueError("Changed choices")
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7582)]
    return {
        "run": 7588,
        "registration": p.REG,
        "sources": [PINS[7582], PINS[7583], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Mean TV and KL and top changes out of 72 per model, previous/signed/capped. Function costs by persistence or reversal, edit or full.",
    }, evaluate(io.load(p.DEST, LOCK), raw)


if __name__ == "__main__":
    io.save(DEST, *report())

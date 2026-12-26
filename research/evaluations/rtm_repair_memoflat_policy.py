"""R7548. Certify equality of each active relation coefficient without a tolerance."""

import numpy as np
import rtm_repair_memofeedback_data as src

io, PINS = src.io, src.PINS
REG = "86fd4a43f65d073b7ca91d168870690883eba3cc"
FIXED = np.array([[2.0, 2.0], [0.0, 2.0]])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoflat-{label}.json"


DEST = file(7548, "policy")


def policy(raw):
    scales = np.stack([r["scale"][:, 0] for r in raw])
    relation = np.stack([r["channels"].transpose(1, 0, 2, 3)[..., 1::2] for r in raw])
    if (
        scales.shape != (2, 7, 2, 1024, 2)
        or relation.shape != scales.shape
        or not np.isfinite(relation).all()
        or not np.all((scales >= 0) & (scales <= 2))
    ):
        raise ValueError("Unmatched relation states")
    same = scales == FIXED[:, None, None, None, :]
    inactive = relation == 0
    # 0: all gains exactly equal. 1: only inactive gains differ.
    # 2: at least one nonzero coefficient has a different gain.
    status = np.where(
        same.all(-1), 0, np.where((same | inactive).all(-1), 1, 2)
    ).astype(np.int8)
    return {"status": status, "fixed": FIXED}


def report():
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7537)]
    return {
        "run": 7548,
        "registration": REG,
        "sources": [PINS[7537], PINS[7538]],
        "layout": "Model, record condition, world, display row. 0 fixed pair, 1 different gain only on a zero score, 2 not certified.",
    }, policy(raw)


if __name__ == "__main__":
    io.save(DEST, *report())

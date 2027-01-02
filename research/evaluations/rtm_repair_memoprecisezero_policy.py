"""R7888. Freeze exact collision classes, separate from the old diagnostic set."""

import numpy as np
import rtm_repair_memoprecise_data as src
from rtm_repair_memocalc_policy import paired, sign

io, PINS = src.io, src.PINS
REG = "39ab94013fb60d74fcc06b465765cf47d0c160f7"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoprecisezero-{label}.json"


DEST = file(7888, "policy")


def policy(d, raw):
    keys = d["testKey"]
    if keys.shape != (64, 2, 2, 2, 2, 3, 57) or not np.isfinite(keys).all():
        raise ValueError("Unexpected keys")
    clean = np.stack([keys[:, :, t, t, 0] for t in (0, 1)], 2).reshape(256, 3, 57)
    groups = []
    blank = []
    for length in [19, 57]:
        x = clean[:, :, :length].reshape(256, -1)
        groups.append(np.unique(x, axis=0, return_inverse=True)[1].ravel())
        blank.append((x == 0).all(1))
    ids = d["diagIndex"].reshape(18, 2)
    if (
        (ids[:, 0] % 2).any()
        or not np.array_equal(ids[:, 1], ids[:, 0] + 1)
        or len(np.unique(ids)) != 36
    ):
        raise ValueError("Unpaired diagnostics")
    if d["diagKey"][..., :19].any():
        raise ValueError("Expected only blank cases")
    diag = np.stack([sign(paired(r["diagLogits"].reshape(18, 2, 13, 2))) for r in raw])
    norm = np.stack([r["diagNorm"] for r in raw])
    if norm.shape != (2, 36) or not (norm >= 0).all():
        raise ValueError("Invalid write norm")
    return {
        "classes": np.stack(groups),
        "blank": np.stack(blank),
        "diag": diag,
        "norm": norm,
        "index": ids[:, 0],
    }


def report():
    d = io.load(src.DEST, PINS[7882])
    raw = [io.load(src.file(n, m), PINS[n]) for n, m in enumerate(src.MODELS, 7883)]
    return {
        "run": 7888,
        "registration": REG,
        "sources": [PINS[n] for n in (7882, 7883, 7884)],
        "layout": "Clean first display classes, prior 19 vs all 57 per stream. Prior diagnostic votes and norms separate.",
    }, policy(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())

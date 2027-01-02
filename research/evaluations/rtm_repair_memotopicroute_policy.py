"""Freeze a common router readout before checking which services were relevant."""

import numpy as np
import rtm_repair_memotopic_data as source

io, PINS = source.io, source.PINS
REG = "4ec556af28cb6ebcafc0f27e31d43a6cfa61a103"
ARMS = ("initial", "slot", "external")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotopicroute-{label}.json"


DEST = file(8092, "policy")


def freeze(keys, raw, y):
    if keys.shape != (256, 8) or not np.isin(keys, (0, 1)).all():
        raise ValueError("Expected public receipts only")
    weights = np.stack(
        [
            np.stack(
                (np.full(6, 1 / 6, np.float32), r["slot_router"], r["external_router"])
            )
            for r in raw
        ]
    )
    scale = np.stack([r["scale"] for r in raw])
    if (
        weights.shape != (2, 3, 6)
        or scale.shape != (2, 6)
        or not np.isfinite(weights).all()
        or not np.isfinite(scale).all()
        or (scale <= 0).any()
    ):
        raise ValueError("Invalid learned selection parameters")
    diff = np.subtract(y["sim"][:, 256:, 0], y["sim"][:, 256:, 1], dtype=np.float32)
    feat = (diff / scale[:, None, :]).astype(float)
    margin = feat @ weights.astype(float).transpose(0, 2, 1)
    # Read with the same coefficients, replacing the neural write with a known rule.
    bits = keys.astype(int)
    flipped = bits[:, 4::2] ^ bits[:, 5::2]
    if not (flipped.sum(1) == 1).all():
        raise ValueError("Expected opposite directions")
    selected = flipped[np.arange(256)[None, :, None], (margin < 0).astype(int)]
    seven = (bits[None, :, 0, None] ^ selected) & (margin != 0)
    other_eight, preferred_six = bits[:, 1:3].T
    qty = np.where((other_eight & preferred_six)[None, :, None], 6 + seven, 8)
    lane = bits[:, 3] ^ (1 - preferred_six)
    action = np.stack((np.broadcast_to(lane[None, :, None], qty.shape), qty), -1)
    return {
        "margin": margin,
        "weights": weights,
        "action": action,
        "read": y["pred"][:, :, [0, 2]],
    }


def report():
    d = io.load(source.DEST, PINS[8086])
    raw = [
        io.load(source.file(n, label), PINS[n])
        for n, label in enumerate(source.MODELS, 8087)
    ]
    y = io.load(source.file(8089, "policy"), PINS[8089])
    return {
        "run": 8092,
        "registration": REG,
        "sources": [PINS[n] for n in range(8086, 8090)],
        "arms": ARMS,
        "layout": "Standardized differences over six shared channels. Replay the initial and trained selectors as direct decisions, then retain both neural output pairs without consulting target labels.",
    }, freeze(d["keys"][256:], raw, y)


if __name__ == "__main__":
    io.save(DEST, *report())

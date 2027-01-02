"""R7250. Exact attainable margins against one control with answer access."""

import numpy as np
import rtm_repair_onebound_policy as p

io, PINS = p.io, p.PINS
DEST = p.file(7250, "score")
LOCK = "9ca93fcf7c1f33643eac67f4ad74e329557bf972e5bd239defd68c2632d40623"
COMMIT = "757288e3be27111d3a509b8ca9526edd98f02a18"


def evaluate(diff, weight, side):
    if (
        diff.shape != (3, 2, 4, 128, 3)
        or weight.shape != (3, 4, 128)
        or side.shape != (3, 128)
        or not np.isin(side, [0, 1]).all()
        or not np.isin(diff, range(-2, 3)).all()
        or np.any(diff[..., 0])
        or (weight < 0).any()
        or not np.allclose(weight.sum((1, 2)), 1, rtol=0, atol=1e-12)
    ):
        raise ValueError("Invalid tickets, action differences or mass")
    best = (diff * (0.5 - side[:, None, None, :, None])).max(-1)
    return {
        "upper": np.einsum("pmsq,psq->pm", best, weight),
        "clean": best[:, :, 0].mean(-1),
        "mismatch": (diff != 0).sum((2, 3, 4)),
        "favorable": (best > 0).sum((2, 3)),
    }


def report():
    if PINS[7249] != LOCK:
        raise ValueError("Changed vote differences")
    f = io.load(p.DEST, LOCK)
    side = np.stack(
        [io.load(src.DEST, PINS[n])["index"][:, 2] for n, src in p.previous.PANELS]
    )
    return {
        "run": 7250,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7186, 7201, 7225, 7249)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Expected and clean maximum advantage in proportions. Mismatch is out of 1536 votes and favorable is out of 512 state-question pairs. Retrospective, selected on the last panel.",
    }, evaluate(f["diff"], f["weight"], side)


if __name__ == "__main__":
    io.save(DEST, *report())

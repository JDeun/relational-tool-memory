"""R9565. Isolate the incremental contribution of U in three trained routes."""

import numpy as np
import rtm_repair_memodayweakwrite_qwen as m
from rtm_repair_memodaytwinnative_score import contrasts
from rtm_repair_memodaywriter_score import evaluate


def effects(result):
    # Keep the same draw in each member of each comparison.
    ctx = np.take(result["context"][:, 0], [0, 1, 4, 5, 6, 7], axis=2)
    ctx = ctx.reshape(2, 2, 3, 2, 512, 16)
    change, ci = contrasts(ctx)
    diff = change[:, 0, :, 1]
    shared = change[:, 1, :, 1]
    bounds = ci[:, 0, :, 1]
    useful = (diff >= 1) & (bounds[..., 0] > 0) & (shared >= -1) & result["restored"]
    return {"diff": diff, "bounds": bounds, "shared": shared, "useful": useful}


def report():
    s = evaluate(m.read(9564)["scores"], m.w.read(9550)["index"], m.w.read(9551))
    del s["improved"], s["superior"]
    s.update(effects(s))
    return {
        "run": 9565,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9550, 9551, 9564)],
        "arms": m.ARMS,
        "seed": 946101,
        "layout": "Same held-out panel. Full minus U removed in internal, learned direct x, learned direct z order. Requires R9566 checks.",
    }, s


if __name__ == "__main__":
    m.io.save(m.file(9565, "score"), *report())

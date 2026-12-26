"""R9557. Seal all response surfaces, including reverse and old-only controls."""

import numpy as np
import rtm_repair_memodaywriter_data as m


def freeze(pred):
    if pred.shape != (8, 9, 16, 16) or not np.isfinite(pred).all():
        raise ValueError("Bad writer responses")
    return np.concatenate([pred, pred[:1, ::-1], pred[:1]])


def report():
    return {
        "run": 9557,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9555, 9556)],
        "arms": m.ARMS,
        "layout": "FP32 response surfaces. Last arm is indexed only by the original source direction. No truth or query history.",
    }, {"scores": np.stack([freeze(m.read(n)["pred"]) for n in (9555, 9556)])}


if __name__ == "__main__":
    m.io.save(m.file(9557, "policy"), *report())

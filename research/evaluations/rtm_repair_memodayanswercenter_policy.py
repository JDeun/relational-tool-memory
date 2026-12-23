"""R9479. Remove only the per-language mean answer margin of the training split."""

import numpy as np
import rtm_repair_memodayanswercenter_qwen as m
import rtm_repair_memodaytwinnative_data as held
from rtm_repair_memodaytwinnative_policy import decode, heads, prior

LANG = np.arange(16) // 4 % 2


def center(train, raw, weights):
    values = train["logits"].astype(float)
    if values.shape != (16, 2, 16, 2) or not np.array_equal(
        train["tokens"], raw["tokens"]
    ):
        raise ValueError("Training panel mismatch")
    margins = values[..., 0] - values[..., 1]
    bias = np.array([margins[..., LANG == j].mean() for j in (0, 1)])
    logits = raw["logits"].astype(float)
    logits[..., 0] -= bias[LANG]
    return bias, decode(raw | {"logits": logits}, weights)


def report():
    fitted = prior.read(9389)
    result = [
        center(m.read(9477 + i), held.read(9458 + i), heads(fitted, i)) for i in (0, 1)
    ]
    bias, scores = map(np.stack, zip(*result, strict=True))
    return {
        "run": 9479,
        "registration": m.REG,
        "sources": [m.PINS[i] for i in (9389, 9458, 9459, 9477, 9478)],
        "arms": held.ARMS,
        "layout": "Training mean Yes minus No by language. Margins have R9460 axes. Centering precedes sigmoid and endpoint aggregation. Frozen x and z unchanged.",
    }, {"bias": bias, "scores": scores}


if __name__ == "__main__":
    m.io.save(m.file(9479, "policy"), *report())

"""R8651. Choose probes and freeze the override veto before any replies."""

import numpy as np
import rtm_repair_memodaynoise_data as data
from rtm_repair_memodayprobe_policy import two


def masks(scores):
    if scores.shape != (2, 3, 8, 512) or not np.isfinite(scores).all():
        raise ValueError("Invalid internal or lexical scores")
    x, y = scores[:, :, 0], scores[:, :, 7]
    agree = (x >= 0) == (y >= 0)
    # Lexicographic order with original position breaking exact ties.
    row = abs(x).reshape(-1, 8)
    mask = np.zeros_like(row, dtype=bool)
    rank = np.lexsort((row, agree.reshape(-1, 8)))
    np.put_along_axis(mask, rank[:, :2], True, axis=1)
    common = mask.reshape(x.shape)
    ask = np.stack([common, common, two(abs(x)), two(abs(y)), common, common], axis=2)
    accept = ask.copy()
    accept[:, :, :2] &= ~agree[:, :, None]
    return {"ask": ask, "accept": accept}


def report():
    return {
        "run": 8651,
        "registration": data.REG,
        "sources": [data.PINS[8645]],
        "arms": data.ARMS[:6],
        "layout": "First two protect agreements. Same budget even when overriding a check is vetoed.",
    }, masks(data.prior.read(8645)["score"])


if __name__ == "__main__":
    data.io.save(data.file(8651, "policy"), *report())

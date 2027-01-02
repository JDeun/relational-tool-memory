"""R6267. Exact native-output agreement under unseen audited credit counts."""

import numpy as np
import rtm_repair_credit_probe as probe
import rtm_repair_notice_target as old

data = probe.data
io = data.io
PINS = data.PINS
DEST = data.file(6267, "score")


def weights(topic, cases, c):
    w = np.zeros((len(topic), 4, 4, 4))
    prior = (c + 1) / 8
    for e, share in enumerate((prior, 1 - prior)):
        high = cases[:, e] ^ topic[:, None]
        p = np.where(high[:, :, None] == np.arange(2), 0.5, 0.125)
        flip = cases[None, :, :] != cases[:, None, :]
        w += (
            share
            * 0.25
            * np.where(flip, p[:, :, None, None], 1 - p[:, :, None, None]).prod(-1)
        )
    np.testing.assert_allclose(w.sum((-1, -2)), 1.0, rtol=0, atol=1e-13)
    return w


def report():
    a = io.load(data.notice.DEST, PINS[6254])
    b = io.load(data.DEST, PINS[6262])
    x = io.load(old.DEST, PINS[6259])
    pred = io.load(probe.DEST, PINS[6266])["prediction"]
    cases = a["cases"]
    w = np.stack([weights(x["topic"], cases, c) for c in b["hold"]], 2)
    valid = np.ones(pred.shape[:-1], bool)
    for axis in (0, 1):
        code = x["target"][:, axis, :, 1]
        # Per-tool evaluation avoids expanding the strings across the full grid.
        for f in range(6):
            mask = a["family"] == f
            correct = code[f, cases[:, axis]]
            valid[:, :, :, mask] &= code[f][pred[..., axis][:, :, :, mask]] == correct
    return {
        "run": 6267,
        "registration": data.REG,
        "sources": [PINS[i] for i in (6254, 6259, 6262, 6266)],
        "layout": "Correctness for both actual target outputs. Last two axes prior and current pair integrated exactly in success.",
    }, {"weight": w, "correct": valid, "success": (valid * w).sum((-1, -2))}


if __name__ == "__main__":
    io.save(DEST, *report())

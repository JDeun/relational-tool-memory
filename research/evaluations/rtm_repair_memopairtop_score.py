"""R8285. Compare top-two separation and maximal response uncertainty at one bit."""

import numpy as np
import rtm_repair_memopair_data as d
import rtm_repair_memopairall_policy as old
import rtm_repair_memopairtop_policy as p
from rtm_repair_memopair_observe import draws, interval, present

io, PINS = d.io, d.PINS
LOCK = "5318e728bafbc95a705799000a12560b046790e343d0bcfc231fc59e147f7269"
COMMIT = "a6c2dae95a3fa2fec73c6a412b07372ef112b096"
DEST = p.file(8285, "score")


def results(h, b, a, z, reply):
    target = b["kind"][None, None, :] ^ 1
    m, i, j = np.ogrid[:2, :28, :128]
    win = h["best"][m, i, j, reply] == target
    prev = z["byWording"][..., [0, 3], 4]
    diff = win.sum(1)[..., None] - prev
    ci = interval((draws(b["group"], 828404) @ diff) / (28 * 128))
    delta = diff.sum(1) / (28 * 128)
    label = np.stack([z["reply"], reply], -1)
    rule = np.take_along_axis(h["noisy"], label[..., None], -1)[..., 0]
    wrong = np.take_along_axis(h["noisy"], 1 - label[..., None], -1)[..., 0]
    noisy = (9 * (rule == target[..., None]) + (wrong == target[..., None])).mean(
        (1, 2)
    ) / 10
    counts = np.column_stack((win.sum((1, 2)), z["counts"][:, :, 4]))
    bound = np.sort(h["mass"], axis=-1)[..., -2:].sum(-1)
    if (a["value"] > bound[..., None] + 1e-12).any():
        raise ValueError("Binary information bound")
    return {
        "counts": counts,
        "delta": delta,
        "interval": ci,
        "improved": ((delta >= 0.01) & (ci[..., 0] > 0)).all(-1),
        "noisyRate": noisy,
        "bound": bound,
        "byWording": win.sum(1),
        "byMask": win.sum(2),
        "reply": reply,
    }


def report():
    if PINS.get(8284) != LOCK:
        raise ValueError("Missing freeze")
    h = io.load(p.DEST, LOCK)
    b = io.load(d.file(8276, "score"), PINS[8276])
    a = io.load(old.DEST, PINS[8281])
    z = io.load(old.file(8282, "score"), PINS[8282])
    reply, _ = present(
        io.load(d.old.old.DEST, PINS[8167]), io.load(d.DEST, PINS[8272]), h["choice"]
    )
    return {
        "run": 8285,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8167, 8272, 8276, 8281, 8282, 8284)],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Top-two, entropy, historical, gap and expected success. 10% bit error secondary, entropy then top-two.",
    }, results(h, b, a, z, reply)


if __name__ == "__main__":
    io.save(DEST, *report())

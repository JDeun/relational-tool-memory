"""R6945. Query-specific reference for a two-pass internal evidence read."""

import numpy as np
import rtm_repair_canary_data as data
import rtm_repair_readback_policy as read

io, PINS = data.io, data.PINS
REG = "583f3939ab53946e670f6a02e3041ed472a57fd1"
METHODS = (
    "reference",
    "off",
    "damage",
    "invert",
    "previous",
    "explicit",
    "two_order_off",
    "two_order_blank",
    "two_order_on",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-readref-{label}.json"


DEST = file(6945, "policy")


def policies(raw, conditional):
    if raw.shape != (3, 1024, 3) or not np.isfinite(raw).all():
        raise ValueError("Bad reference panel")
    cue, off, blank = raw
    # Expand signed writes into the same display/first sign/receipt layout.
    # An absent write cannot carry u or v, and blank cannot carry d either.
    for x, rep in [(off, 4), (blank, 8)]:
        if not np.array_equal(x, np.repeat(x[::rep], rep, axis=0)):
            raise ValueError("Reference leaked evidence")
    i = np.arange(len(cue))
    d, u, z = read.layer.rows(64).T
    given = np.column_stack([u, u * z])
    # xor 2 negates u and u*z together. xor 12 switches display and d.
    damaged = cue[i ^ 1]
    offset = np.roll(off, 16, axis=0)
    signs = np.stack(
        [
            np.sign(delta[:, :2])
            for delta in (
                cue - off,
                off - off,
                damaged - off,
                cue - cue[i ^ 2],
                cue - offset,
            )
        ]
        + [given] * 4
    ).astype(np.int8)

    def both(x):
        return (x[:, 2] - x[i ^ 12, 2]) / 2

    route = [
        cue[:, 2],
        off[:, 2],
        damaged[:, 2],
        cue[:, 2],
        cue[:, 2],
        cue[:, 2],
        both(off),
        both(blank),
        both(cue),
    ]
    scores = np.stack(
        [
            read.base.unpack(read.combine(d, *bits.T, r, conditional))
            for bits, r in zip(signs, route, strict=True)
        ]
    )
    return signs, scores


def report():
    source = io.load(read.DEST, PINS[6942])
    means = io.load(data.DEST, PINS[6933])["mean"]
    raw = []
    for n, m in enumerate(data.MODELS, 6934):
        center, scale, w = (source[m + k] for k in ("Center", "Scale", "Weight"))
        panel = io.load(data.file(n, m), PINS[n])

        def decode(x, center=center, scale=scale, w=w):
            return (read.layer.expand(x).astype(float) - center) / scale @ w

        raw.append(
            np.stack(
                [
                    source["decoded"][n - 6934],
                    decode(panel["inside"]),
                    decode(panel["direct"]),
                ]
            )
        )
    signs, scores = (
        np.stack(a) for a in zip(*(policies(x, means) for x in raw), strict=True)
    )
    return {
        "run": 6945,
        "registration": REG,
        "sources": [PINS[n] for n in (6933, 6934, 6935, 6942)],
        "methods": METHODS,
        "layout": "R6942 decision axes. Raw by model, on/off/blank, row, u/v/r. Sign by model, policy, row and u/v. The two displayed orders swap d and keep u,z. No new calls or fits.",
    }, {
        "raw": np.stack(raw),
        "sign": signs,
        "score": scores,
        "choice": read.vote(scores),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

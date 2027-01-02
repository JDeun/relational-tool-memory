"""R6580. Same inspection times and sources, one of two single-bit questions."""

import numpy as np
import rtm_repair_substitute_stream as stream

io = stream.io
PINS = stream.PINS
DEST = stream.file(6580, "check")


def report():
    z = io.load(stream.DEST, PINS[6579])
    v = io.load(stream.mass.previous.score.channel.DEST, PINS[6412])
    sign = np.sign(v["part"].sum(-1))
    selected = z["selected"]
    available = selected >= 0
    if (available.reshape(2, stream.PATHS, -1, 2).sum(-1) != 1).any():
        raise ValueError("Unbalanced budget")

    def inspect(x):
        y = np.take_along_axis(x, selected.clip(0)[..., None], axis=-1)[..., 0]
        return np.where(available, y, -1).astype(np.int8)

    flag = inspect(z["event"])
    mismatch = np.stack(
        [inspect(sign[ids] != sign[z["observed"]]) for ids in z["clean"]]
    )
    np.testing.assert_array_equal(flag, mismatch[0])
    if ((mismatch < 0) != (selected < 0)).any():
        raise ValueError("Unpaid reply")
    return {
        "run": 6580,
        "registration": stream.REG,
        "sources": [PINS[i] for i in (6412, 6579)],
        "layout": "Trace passed to policy. Selected source or -1 and a single paid bit or -1. Flag answers whether a rewrite occurred. Mismatch answers whether the observed sign differs from the original sign. No rate, clean index, time boundary or uninspected answer.",
    }, {
        "observed": z["observed"],
        "ticket": z["ticket"],
        "selected": selected,
        "flag": flag,
        "mismatch": mismatch,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

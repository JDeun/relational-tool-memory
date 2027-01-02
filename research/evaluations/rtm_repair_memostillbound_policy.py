"""R8371. Exhaust the eight hard writes for every input before using targets."""

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillprobe_data as d
from rtm_repair_memopair_support import table
from rtm_repair_memostillprobe_policy import join

io, PINS = h.io, h.PINS
REG = "0a6d8b772015ba91d0495bf8c9066e244ba4ef5e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostillbound-{label}.json"


DEST = file(8371, "policy")


def full(gate, extra, j):
    slot, writes = join(gate, extra, j)
    order = slot.reshape(256, 8).argsort(axis=1)
    return np.take_along_axis(writes.reshape(256, 8, 8), order[..., None], axis=1)


def report():
    gate = io.load(h.DEST, PINS[8353])
    inner = []
    for j, name in enumerate(d.MODELS):
        extra = io.load(d.file(8363 + j, name), PINS[8363 + j])
        inner.append(full(gate, extra, j))
    return {
        "run": 8371,
        "registration": REG,
        "sources": [PINS[n] for n in (8353, 8363, 8364)],
        "layout": "For each request, enumerate every single signed rule, then all eight display positions. This is a finite panel, not a bound for other weights or states.",
    }, {
        "internal": np.stack(inner),
        "direct": table()[:, gate["states"]].transpose(1, 0, 2).astype(bool),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

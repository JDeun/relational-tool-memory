"""R8302. Separate role supervision, location, nonlinearity and language."""

import numpy as np
import rtm_repair_memobindroles_policy as h
from rtm_repair_memobindablate_methods import ablate

p, REG, io, PINS = h.p, h.p.REG, h.io, h.PINS


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memobindablate-{label}.json"


DEST = file(8302, "policy")


def languages(v, source):
    return [
        source["language"][128 * j + v[part + "Index"]]
        for j, part in enumerate(("train", "test"))
    ]


def predictions(v, lang, gate, j):
    x = io.load(p.file(8294 + j, p.MODELS[j]), PINS[8294 + j])
    a = ablate(h.features(x, "train"), v["labels"], h.features(x, "test"), *lang)
    scores = np.column_stack(
        (
            gate["roles"][j].prod(-1),
            a["end"].prod(-1),
            a["linear"],
            a["quadratic"],
            a["separate"].prod(-1),
        )
    )
    allow = (scores > 0) & gate["scope"][j, :512, None]
    np.testing.assert_array_equal(allow[:, 0], gate["allow"][j, :, 0])
    return {**a, "allow": allow}


def report():
    v = io.load(p.DEST, PINS[8293])
    lang = languages(v, io.load(p.p.DEST, PINS[8272]))
    gate = io.load(h.DEST, PINS[8296])
    return {
        "run": 8302,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8293, 8294, 8295, 8296)],
        "arms": ("role", "end", "linear", "quadratic", "separate"),
        "layout": "Common last-query scope. Separate is a secondary language-specific fit.",
    }, h.stack([predictions(v, lang, gate, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())

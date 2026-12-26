"""R7481. Slice a live timing challenge without labels or unobserved histories."""

import numpy as np
import rtm_repair_memobind_data as prior

io, PINS, MODELS, WEIGHTS = prior.io, prior.PINS, prior.MODELS, prior.WEIGHTS
REG = "732ff07369535b96a70967ee15883eca70161dbd"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocost-{label}.json"


DEST = file(7481, "data")
TRAINED = ("direction", "condition_weight", "metric_weight")


def design():
    i = np.arange(32)
    # Invertible on the five low bits. Neither domain fixes the world.
    l = i & 1
    m = i >> 1 & 1
    k = i >> 2 & 1
    s = i >> 3 & 1
    w = (i >> 4) ^ l
    return np.stack([i, l, m, k, s, w], axis=1)


def displays():
    i, l, m, k, s, _ = design().T
    base = i * 2 + l
    role = 1920 + (((base * 2 + m) * 2 + k) * 2) * 2
    ix = np.stack(
        [
            384 + (((base * 2 + m) * 2 + k) * 2 + s) * 2,
            1408 + (base * 2 + k) * 2,
            1664 + (base * 2 + m) * 2,
            role,
            role + 2,
        ],
        axis=1,
    )
    return ix[..., None] + np.arange(2)


def bundle(d, raw):
    if len(raw) != 2:
        raise ValueError("Expected two backbones")
    calls = []
    for i, _, _, _, _, w in design():
        a, b, q = d["runs"][i]
        calls.append([a[0], a[1 + w], b[0], b[1 + w], *q])
    out = {"calls": np.array(calls)}
    for r, name in zip(raw, MODELS, strict=True):
        if not np.array_equal(r["counts"], [384, 1024, 256, 256, 1024]):
            raise ValueError("Unexpected order")
        ix = displays()
        lengths = r["tokens"][ix]
        if not np.array_equal(lengths[:, :, 0], lengths[:, :, 1]):
            raise ValueError("Unequal display lengths")
        out[name + "_tokens"] = lengths
        out[name + "_ids"] = r["neutral"][ix]
        for key in WEIGHTS:
            out[name + "_old_" + key] = d[name + "_" + key]
        for kind in ("internal", "external"):
            for key in TRAINED:
                out[name + "_" + kind + "_" + key] = r[kind + "_" + key]
    return out


def report():
    d = io.load(prior.DEST, PINS[7475])
    raw = [io.load(prior.file(n, m), PINS[n]) for n, m in enumerate(MODELS, 7476)]
    return {
        "run": 7481,
        "registration": REG,
        "sources": [PINS[n] for n in (7475, 7476, 7477)],
        "layout": "One realized pair of observations and one query with two candidate returns per item. Tokens in order main, name, function, role, reversed role header. Only trained weights and tokens are transferred.",
    }, bundle(d, raw)


if __name__ == "__main__":
    io.save(DEST, *report())

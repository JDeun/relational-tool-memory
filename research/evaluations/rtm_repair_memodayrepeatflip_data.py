"""R8848. Frozen confirmation inputs for matched intermittent and continuous monitoring."""

import numpy as np
import rtm_repair_memodaystopflip_data as prior

io, PINS, ARMS, DELAY, NAMES = (
    prior.io,
    prior.PINS,
    prior.ARMS,
    prior.DELAY,
    prior.NAMES,
)
REG = "314aafc6a492393ddcf60d58ac911874427b7f69"
SEEDS = range(884801, 884865)


def file(n, label):
    if n not in range(8848, 8853) or NAMES[n - 8848] != label:
        raise ValueError("Invalid cadence study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrepeatflip-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 8848]), PINS[n])


def generate(index):
    rows = [prior._sample(seed)[index] for seed in SEEDS]
    return {
        k: np.stack([r[k] for r in rows], axis=int(k == "probe")).astype(np.int8)
        for k in rows[0]
    }


def channel():
    return prior.channel(generate_panel=generate)


def report():
    public = generate(0)
    if len(SEEDS) != 64 or any(x.shape != (64, 128, 8) for x in public.values()):
        raise ValueError("Unexpected stream count")
    return {
        "run": 8848,
        "registration": REG,
        "sources": [],
        "seeds": list(SEEDS),
        "layout": "Paired reliability conditions on 64 new streams. Only the two histories, version and public tie order are available.",
    }, public


if __name__ == "__main__":
    io.save(file(8848, "data"), *report())

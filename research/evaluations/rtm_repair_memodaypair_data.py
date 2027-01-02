"""R8383 public delivery records and one matched training outcome per account."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS = data.io, data.PINS
REG = "f3f82f65ee1da1cb2a633b2d9a26c8083c827c52"
MODELS, NAMES = data.MODELS, data.NAMES


def file(n, label):
    if n not in range(8383, 8389) or label != NAMES[n - 8383]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaypair-{label}.json"


def read(n):
    if n not in range(8383, 8389):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8383]), PINS[n])


def _tree(plan, a, h):
    """Keep only query positions determined from reference and archived records."""
    tree = plan(a, h)
    first, second = tree["first"], tree["second"]
    if first.shape != (len(a),) or second.shape != (len(a), 4):
        raise ValueError("Expected one initial probe and four conditional probes")
    for indices in (first, second):
        if indices.dtype.kind not in "iu" or np.any((indices < 0) | (indices >= 4)):
            raise ValueError("Probe outside the first four SKUs")
    if np.any(first[:, None] == second):
        raise ValueError("Repeated probe")
    return first.copy(), second.copy()


def _panel(train, forks, a, h, source, plan):
    train_first, train_second = _tree(plan, train["a"], train["h"])
    first, second = _tree(plan, a, h)
    return {
        "trainA": train["a"],
        "trainH": train["h"],
        "trainY": train["y"][np.arange(len(train["a"])), forks],
        "trainFirst": train_first,
        "trainSecond": train_second,
        "a": a,
        "h": h,
        "first": first,
        "second": second,
        "prompts": source["prompts"],
        "general": source["general"],
    }


def report():
    from rtm_repair_memodaypair_plan import plan

    train = data.simulate(838301, 8192, True)
    forks = np.random.default_rng(838303).integers(4, size=8192)
    a, h = data.public(838302, 1024)
    source = data.read(8377)
    return {
        "run": 8383,
        "registration": REG,
        "sources": [PINS[8377]],
        "seeds": [838301, 838302, 838303],
        "sqlite": sqlite3.sqlite_version,
        "layout": (
            "One of four matched outcomes per training account, public records only "
            "for new accounts. Probe SKUs 0 to 3, second indexed by first day code. "
            "Target SKUs 4 to 7 use prompt index item - 2 + 6 * language."
        ),
    }, _panel(train, forks, a, h, source, plan)


if __name__ == "__main__":
    io.save(file(8383, "data"), *report())

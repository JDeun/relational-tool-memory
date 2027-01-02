"""R8440. Fresh public delivery histories for frozen-model replication."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "3071887d679f81804540005b8c6ccb1d9729bb84"
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8440, 8446) or label != NAMES[n - 8440]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayrisk-{label}.json"


def read(n):
    if n not in range(8440, 8446):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8440]), PINS[n])


def report():
    import rtm_repair_memodaypair_data as base

    source = base.read(8383)
    a, h = data.public(844001, 2048)
    pair = np.random.default_rng(844002).permutation(np.arange(len(a)) % 8)
    return {
        "run": 8440,
        "registration": REG,
        "sources": [PINS[8383]],
        "seeds": [844001, 844002],
        "sqlite": sqlite3.sqlite_version,
        "layout": "Public catalogs, old days and one balanced target and language per account. No first/second choices, actual receipts or current days.",
    }, {
        "a": a,
        "h": h,
        "item": 4 + pair % 4,
        "korean": pair // 4,
        "prompts": source["prompts"],
        "general": source["general"],
    }


if __name__ == "__main__":
    io.save(file(8440, "data"), *report())

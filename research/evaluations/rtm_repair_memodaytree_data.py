"""R8434. Fresh public delivery histories for frozen-model replication."""

import sqlite3

import numpy as np
import rtm_repair_memomatrix_data as data

io, PINS, MODELS = data.io, data.PINS, data.MODELS
REG = "6dad3a10f80ff2718033e8fa3dd14bdcfcbc7d5a"
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8434, 8440) or label != NAMES[n - 8434]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytree-{label}.json"


def read(n):
    if n not in range(8434, 8440):
        raise ValueError("Unknown run")
    return io.load(file(n, NAMES[n - 8434]), PINS[n])


def report():
    import rtm_repair_memodaypair_data as base

    source = base.read(8383)
    a, h = data.public(843401, 2048)
    pair = np.random.default_rng(843402).permutation(np.arange(len(a)) % 8)
    return {
        "run": 8434,
        "registration": REG,
        "sources": [PINS[8383]],
        "seeds": [843401, 843402],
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
    io.save(file(8434, "data"), *report())

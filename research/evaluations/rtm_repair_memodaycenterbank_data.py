"""R9031. New bilingual domains with two reference experiences per question."""

import importlib

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "2051a068dffb912eaeaf42c517f5aefe0790c794"
NAMES = ("data", "extra", "qwen", "policy", "score", "verify")
ARMS = ("erased", "internal", "late", "projection", "alwaysInternal", "alwaysLate")


def file(n, label):
    if n not in range(9031, 9037) or NAMES[n - 9031] != label:
        raise ValueError("Bad stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycenterbank-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9031]), PINS[n])


def order():
    return np.random.default_rng(903101).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def build(rows, exclude):
    r = np.asarray(rows)
    if (
        r.shape != (32, 2, 7)
        or r.dtype.kind != "U"
        or np.any(np.char.strip(r) == "")
        or np.unique(r).size != 448
        or set(r.flat) & exclude
    ):
        raise ValueError("Expected 448 new strings")
    r = r.reshape(64, 7)
    return {
        "questions": r[:, 0],
        "reports": r[np.arange(64)[:, None], 1 + order()],
        "refs": r[:, -2:],
    }


def report():
    from rtm_repair_memodaycenterbank_first import ROWS as first
    from rtm_repair_memodaycenterbank_second import ROWS as second

    exclude = set()
    sources = []
    for tag, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
    ):
        obs = importlib.import_module("rtm_repair_memoday" + tag + "_data").read(n)
        for v in obs.values():
            if v.dtype.kind == "U":
                exclude.update(v.flat)
        if n == 8948:
            head = {k: obs["qwen_" + k] for k in ("mean", "scale", "coef")}
        sources.append(PINS[n])
    return {
        "run": 9031,
        "registration": REG,
        "sources": sources,
        "seed": 903101,
        "layout": "English and Korean choir and bicycle reports. Fixed R8948 readout. Labels excluded.",
    }, build(first + second, exclude) | head


if __name__ == "__main__":
    io.save(file(9031, "data"), *report())

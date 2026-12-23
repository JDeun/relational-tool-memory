"""R9064. New paired policies for retrieval with unavailable originals."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayreroute_data as prev
from rtm_prefix_locks import PINS

REG = "90c6183470aba7d101fa426a793df4cedc1db56f"
NAMES = prev.NAMES
ARMS = (
    "erased",
    "newInternal",
    "newLate",
    "newProjection",
    "oldInternal",
    "oldLate",
    "lexicalLate",
    "alwaysLate",
)


def file(n, label):
    if n not in range(9064, 9070) or NAMES[n - 9064] != label:
        raise ValueError("Bad stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayanchorvote-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9064]), PINS[n])


def order():
    return np.random.default_rng(906401).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def report():
    import importlib

    from rtm_repair_memodayanchorvote_first import ROWS as first
    from rtm_repair_memodayanchorvote_second import ROWS as second

    obs, raw = prev.read(9055), prev.read(9057)
    src = [9055, 9057]
    exclude = set()
    for tag, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
        ("centerbank", 9031),
        ("reroute", 9055),
    ):
        for item in (
            importlib.import_module("rtm_repair_memoday" + tag + "_data")
            .read(n)
            .values()
        ):
            if item.dtype.kind == "U":
                exclude.update(item.flat)
        if n not in src:
            src.append(n)
    items = prev.build(first + second, exclude)
    items["reports"] = np.asarray(first + second).reshape(64, 8)[
        np.arange(64)[:, None], 2 + order()
    ]
    return {
        "run": 9064,
        "registration": REG,
        "sources": [PINS[n] for n in src],
        "seed": 906401,
        "layout": "New radio and animal shelter questions. Earlier pairs used for matched missing-case replacements.",
    }, items | {k: obs[k] for k in ("origin", "mean", "scale", "coef")} | {
        "oldpairs": raw["pairs"],
        "oldrefs": raw["refs"],
        "oldmemory": obs["memory"],
        "oldtext": obs["refs"],
    }


if __name__ == "__main__":
    io.save(file(9064, "data"), *report())

"""R9097. Independent test for changing only the signed relation gain."""

import importlib

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayreroute_data as template
import rtm_repair_memodaytenantflip_data as old
from rtm_prefix_locks import PINS

REG = "7abae0d74e6333305678b4e28223fcaeb931b40a"
NAMES = old.NAMES
ARMS = (
    "erased",
    "double",
    "initial",
    "doubleLate",
    "initialLate",
    "earlyDirect",
    "lateDirect",
    "jointDirect",
)


def file(n, label):
    if n not in range(9097, 9103) or NAMES[n - 9097] != label:
        raise ValueError("Bad stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaystrengthen-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9097]), PINS[n])


def order():
    return np.random.default_rng(909701).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def report():
    from rtm_repair_memodaystrengthen_first import ROWS as first
    from rtm_repair_memodaystrengthen_second import ROWS as second

    seen = set()
    sources = []
    for key, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
        ("centerbank", 9031),
        ("reroute", 9055),
        ("anchorvote", 9064),
        ("tenantflip", 9075),
        ("gradwrite", 9086),
    ):
        mod = importlib.import_module("rtm_repair_memoday" + key + "_data")
        for v in mod.read(n).values():
            if v.dtype.kind == "U":
                seen.update(v.flat)
        sources.append(PINS[n])
    obs = old.read(9075)
    text = template.build(first + second, seen)
    text["reports"] = np.asarray(first + second).reshape(64, 8)[
        np.arange(64)[:, None], 2 + order()
    ]
    init = {k: obs[k] for k in ("loc", "sd", "slopes", "bias", "mean", "scale", "coef")}
    return {
        "run": 9097,
        "registration": REG,
        "seed": 909701,
        "sources": sources,
        "layout": "Cooperative rentals and miniature railway policies. R9075 regressions, no new learned parameters.",
    }, text | init


if __name__ == "__main__":
    io.save(file(9097, "data"), *report())

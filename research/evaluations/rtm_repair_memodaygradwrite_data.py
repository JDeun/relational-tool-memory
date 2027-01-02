"""R9086. New held-out policy bank. Initial projections are pinned before fitting."""

import importlib

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayanchorvote_data as dev
import rtm_repair_memodaytenantflip_data as old
from rtm_prefix_locks import PINS

REG = "68ff460151d0ae02a1b18a32bcc670c040ffea1e"
NAMES = old.NAMES
ARMS = (
    "erased",
    "gradient",
    "initial",
    "transferredLate",
    "trainedLate",
    "earlyDirect",
    "lateDirect",
    "jointDirect",
)


def file(n, label):
    if n not in range(9086, 9092) or NAMES[n - 9086] != label:
        raise ValueError("Bad stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygradwrite-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9086]), PINS[n])


def order():
    return np.random.default_rng(908601).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def report():
    from rtm_repair_memodaygradwrite_first import ROWS as first
    from rtm_repair_memodaygradwrite_second import ROWS as second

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
    ):
        mod = importlib.import_module("rtm_repair_memoday" + key + "_data")
        for v in mod.read(n).values():
            if v.dtype.kind == "U":
                seen.update(v.flat)
        sources.append(PINS[n])
    obs = old.read(9075)
    text = dev.prev.build(first + second, seen)
    text["reports"] = np.asarray(first + second).reshape(64, 8)[
        np.arange(64)[:, None], 2 + order()
    ]
    init = {k: obs[k] for k in ("loc", "sd", "slopes", "bias", "mean", "scale", "coef")}
    train = dev.read(9064)
    return {
        "run": 9086,
        "registration": REG,
        "seed": 908601,
        "sources": sources,
        "layout": "Held-out compost and theatre. Train on radio and shelter prompts only. New report labels excluded.",
    }, text | init | {
        "train_questions": train["questions"],
        "train_reports": train["reports"],
        "train_sign": 2 * dev.labels() - 1,
    }


if __name__ == "__main__":
    io.save(file(9086, "data"), *report())

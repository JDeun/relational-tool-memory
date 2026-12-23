"""R9055. Separate memory and report prompts, with an independent frozen origin."""

import importlib

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycenterbank_data as old
from rtm_prefix_locks import PINS

REG = "f9df5a04a8e4c07fc83e641510b03e30b1100207"
NAMES = ("data", "extra", "qwen", "policy", "score", "verify")
WIDTHS = (4, 8, 16, 32)
ARMS = (
    "erased",
    "retryInternal",
    "retryLate",
    "retryProjection",
    "gatedInternal",
    "gatedLate",
    "alwaysInternal",
    "alwaysLate",
    "topLate",
)


def file(n, label):
    if n not in range(9055, 9061) or NAMES[n - 9055] != label:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreroute-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9055]), PINS[n])


def order():
    return np.random.default_rng(905501).permuted(
        np.tile(np.arange(4), (64, 1)), axis=1
    )


def labels():
    return (order() % 2 == 0).astype(np.int64)


def build(rows, exclude):
    r = np.asarray(rows)
    if (
        r.shape != (32, 2, 8)
        or r.dtype.kind != "U"
        or np.any(np.char.strip(r) == "")
        or np.unique(r).size != 512
        or set(r.flat) & exclude
    ):
        raise ValueError("Expected 512 distinct new strings")
    r = r.reshape(64, 8)
    return {
        "memory": r[:, 0],
        "questions": r[:, 1],
        "reports": r[np.arange(64)[:, None], 2 + order()],
        "refs": r[:, -2:],
    }


def report():
    from rtm_repair_memodayreroute_first import ROWS as first
    from rtm_repair_memodayreroute_second import ROWS as second

    exclude = set()
    sources = []
    for tag, n in (
        ("valve", 8894),
        ("thin", 8913),
        ("anchorread", 8927),
        ("newexit", 8948),
        ("pairedhint", 8955),
        ("packed", 9007),
        ("centerbank", 9031),
    ):
        obs = importlib.import_module("rtm_repair_memoday" + tag + "_data").read(n)
        for a in obs.values():
            if a.dtype.kind == "U":
                exclude.update(a.flat)
        sources.append(PINS[n])
    head = {k: obs[k] for k in ("mean", "scale", "coef")}
    head["origin"] = (
        old.read(9033)["pairs"]
        .astype(float)
        .reshape(32, 2, 2, -1)
        .mean((0, 2))
        .astype(np.float32)
    )
    return {
        "run": 9055,
        "registration": REG,
        "sources": sources + [PINS[9033]],
        "seed": 905501,
        "layout": "Conservatory and ferry. Original memory prompt, separate paraphrase for current reports. Frozen earlier language origins.",
    }, build(first + second, exclude) | head


if __name__ == "__main__":
    io.save(file(9055, "data"), *report())

"""R8964. Paired synthetic migrations with hidden truth and fixed measurement errors."""

from contextlib import ExitStack

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaymigration_sql as sql
from rtm_prefix_locks import PINS

REG = "3dffa4100e54289c83f4761080455bb53ae61d94"
NAMES = ("data", "policy", "score", "verify")
REGIMES = ("shared", "mixed", "independent")
ARMS = (
    "old",
    "pooledSame",
    "distinct",
    "free",
    "repeat",
    "independent",
    "noRelationSame",
)


def file(n, label):
    if n not in range(8964, 8968) or NAMES[n - 8964] != label:
        raise ValueError("Unknown migration stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaymigration-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8964]), PINS[n])


def labels(seeds):
    all_rows = [[sql.labels(s, r) for s in seeds] for r in range(3)]
    return {
        k: np.array([[x[k] for x in rows] for rows in all_rows])
        for k in ("old", "source", "flip")
    }


def design(n, worlds, noise, ties):
    seeds = np.random.default_rng(worlds).integers(1, 2**31, size=n)
    if len(np.unique(seeds)) != n:
        raise ValueError("Duplicate world")
    rng = np.random.default_rng(noise)
    corrupt = np.stack(
        [rng.permutation([True] * 6 + [False] * 18).reshape(8, 3) for _ in seeds]
    )
    rng = np.random.default_rng(ties)
    order = np.stack([rng.permutation(8) for _ in range(8 * n)]).reshape(n, 8, 8)
    rows = []
    for seed in seeds:
        with ExitStack() as stack:
            histories = [
                stack.enter_context(sql.Service(seed, r)).history() for r in range(3)
            ]
            for h, c in histories[1:]:
                np.testing.assert_array_equal(h, histories[0][0])
                np.testing.assert_array_equal(c, histories[0][1])
            rows.append(histories[0])
    return {
        "seeds": seeds,
        "corrupt": corrupt,
        "order": order,
        "history": np.stack([h for h, c in rows]),
        "changed": np.stack([c for h, c in rows]),
    }


def report():
    seeds = (896401, 896402, 896403)
    return {
        "run": 8964,
        "registration": REG,
        "sources": [],
        "seeds": seeds,
        "layout": "Seeds and corruption schedule for the environment only. Strategies see two old receipts, version flags and their own selected diagnostic replies. Legacy tie order is shared. Three regimes per world.",
    }, design(128, *seeds)


if __name__ == "__main__":
    io.save(file(8964, "data"), *report())

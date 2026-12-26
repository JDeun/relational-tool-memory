"""R9453. Twin rule changes and stale responses with identical first reads."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "51f5fc46519d59dcdcbf69b2248b833aaa119688"
NAMES = ["data", "measure", "score", "verify"]


def file(n, label):
    if n not in range(9453, 9457) or label != NAMES[n - 9453]:
        raise ValueError("Unexpected stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaytwincache-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9453]), PINS[n])


POLICIES = ("fresh", "pairs", "uniform", "conflicts", "dp")


def generate(route, seed, count=512):
    from rtm_repair_memodayscalelog_data import history

    rng = np.random.default_rng(seed)
    initial = rng.choice(np.array([-1, 1], np.int8), size=(count, 32))
    items = [history(route, truth, 32, rng) for truth in initial]
    keys, actions = map(np.stack, zip(*items, strict=True))
    positive = (keys == route[:, 1, None]) == (actions == 1)
    if not (positive[..., 0] == positive[..., 1]).all():
        raise ValueError("Inconsistent history")
    old = np.where(positive[..., 0].sum(1) >= 16, 1, -1).astype(np.int8)
    order = np.stack([rng.permutation(32) for _ in range(count)]).astype(np.int8)
    ab = rng.integers(32, size=(count, 2, 32)) < np.array([1, 12])[:, None]
    new_error = rng.integers(32, size=(count, 2, 32)) < np.array([12, 1])[:, None]
    truth = old[:, None] * np.where(ab, -1, 1).astype(np.int8)
    first = truth * np.where(ab[:, ::-1], -1, 1).astype(np.int8)
    second = truth * np.where(new_error, -1, 1).astype(np.int8)
    cache = np.stack(
        [np.stack([first, second], axis=2), np.stack([first, first], axis=2)], axis=1
    )
    return {
        "route": route,
        "keys": keys,
        "actions": actions,
        "old": old,
        "order": order,
        "truth": truth,
        "cache": cache,
    }


def report():
    import rtm_repair_memodayscalelog_data as h

    return {
        "run": 9453,
        "registration": REG,
        "sources": [PINS[9329]],
        "seed": 945301,
        "layout": "History, independent or shared cache errors, twin regime, replica and site. Both regimes return the identical first reply.",
    }, generate(h.read(9329)["route"], 945301)


if __name__ == "__main__":
    io.save(file(9453, "data"), *report())

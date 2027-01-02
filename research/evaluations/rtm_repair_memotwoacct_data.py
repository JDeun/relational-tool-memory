"""R8398. Shuffled public requests, without store access, for bilingual binding."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "067b1a4040592332d648131f399a414249b82450"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8398, 8404) or label != NAMES[n - 8398]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwoacct-{label}.json"


def read(n):
    if n not in range(8398, 8404):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8398]), PINS[n])


ACCOUNTS = ("K17", "M42")


def panel(families, seed):
    table = np.asarray(families)
    if table.shape != (24, 2, 8) or table.dtype.kind != "U":
        raise ValueError(
            "Each bilingual family must contain two events, two roles and four actions"
        )
    rng = np.random.default_rng(seed)
    # Keep the SKU unchanged across the whole account and language crossing.
    sku = 4 + rng.permutation(np.arange(24) % 4)
    context = rng.permutation(96)
    rows, meta = [], []
    for group, language, flip, target, order in product(
        range(24), range(2), range(2), range(2), range(2)
    ):
        template = table[group, language]
        events = [
            template[k].format(account=ACCOUNTS[k ^ flip]) for k in (order, order ^ 1)
        ]
        question = template[2 + target]
        pair = len(rows) // 2
        for kind in (0, 1 + (group + 2 * flip + target + order) % 3):
            action = template[4 + kind].format(sku=1 + sku[group])
            rows.append([*events, question, action])
            meta.append(
                (
                    pair,
                    group,
                    flip ^ target,
                    flip ^ order,
                    language,
                    kind,
                    sku[group],
                    context[4 * group + 2 * flip + target],
                )
            )
    perm = rng.permutation(len(rows))
    data = np.array(rows)[perm]
    if len(set(map(tuple, data))) != len(rows) or any(
        not x.strip() or "\n" in x or "{" in x for x in data.flat
    ):
        raise ValueError("Malformed or duplicate requests")
    labels = dict(
        zip(
            ("pair", "group", "account", "first", "language", "kind", "sku", "context"),
            np.array(meta)[perm].T,
            strict=True,
        )
    )
    return {"test": data, **labels}


def truth():
    from rtm_repair_memotwoacct_panel import FAMILIES

    return panel(FAMILIES, 839802)


def report():
    from rtm_repair_memotwoacct_train import FAMILIES

    train = panel(FAMILIES, 839801)
    test = truth()
    if set(map(tuple, test["test"])) & set(map(tuple, train["test"])):
        raise ValueError("Cross-split request repeat")
    p = io.ROOT / "rtm-autoresearch-8392-prefix-repair-memodayhold-data.json"
    general = io.load(p, PINS[8392])["general"]
    ordinary = np.full((len(general), 4), "", dtype=general.dtype)
    ordinary[:, 3] = general
    sign = np.stack([train["first"] == train["account"], train["kind"] == 0], 1)
    return {
        "run": 8398,
        "registration": REG,
        "sources": [PINS[8392]],
        "seeds": [839801, 839802],
        "layout": "Four public text spans per request, 768 training, 768 held-out and 120 ordinary. Train signs +1 for first event, +1 to permit. No test labels, pair IDs, account records or delivery answers.",
    }, {
        "train": train["test"],
        "sign": 2 * sign.astype(np.int8) - 1,
        "test": test["test"],
        "ordinary": ordinary,
    }


if __name__ == "__main__":
    io.save(file(8398, "data"), *report())

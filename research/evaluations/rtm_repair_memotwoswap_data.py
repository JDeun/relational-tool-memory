"""R8410. New expression families, explicit near negatives and mirrored contexts."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "f31aed729fc3308868ec4502bedbef91f4960d6c"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8410, 8416) or label != NAMES[n - 8410]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwoswap-{label}.json"


def read(n):
    if n not in range(8410, 8416):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8410]), PINS[n])


def truth():
    from rtm_repair_memotwoswap_left import FAMILIES as left
    from rtm_repair_memotwoswap_right import FAMILIES as right

    families = np.asarray((*left, *right))
    if families.shape != (24, 2, 9):
        raise ValueError("Expected two sets of twelve bilingual families")
    rng = np.random.default_rng(841002)
    sku = 5 + rng.permutation(np.arange(24) % 4)
    texts, meta = [], []
    accounts = ("K17", "M42")
    for g, lang, flip, target, order in product(
        range(24), range(2), range(2), range(2), range(2)
    ):
        table = families[g, lang]
        events = [
            table[k].format(account=accounts[k ^ flip]) for k in (order, order ^ 1)
        ]
        pair = len(texts) // 3
        for kind in (0, 1 + (g + 2 * flip + target) % 3, 4):
            texts.append(
                [*events, table[2 + target], table[kind + 4].format(sku=sku[g])]
            )
            meta.append([pair, g, lang, flip ^ target, flip ^ order, kind])
    permutation = rng.permutation(len(texts))
    keys = ("pair", "group", "language", "account", "first", "kind")
    labels = dict(zip(keys, np.asarray(meta)[permutation].T, strict=True))
    return {"test": np.asarray(texts)[permutation], **labels}


def mirror(parts):
    # Compute the second input by its text, without inspecting evaluation labels.
    index = {tuple(r): i for i, r in enumerate(parts)}
    if len(index) != len(parts):
        raise ValueError("Duplicated request")
    reverse = np.array([index[b, a, q, t] for a, b, q, t in parts])
    np.testing.assert_array_equal(reverse[reverse], np.arange(len(parts)))
    return reverse


def report():
    import rtm_repair_memotwoacct_data as base
    from rtm_repair_memotwoacct_train import FAMILIES as training
    from rtm_repair_memotwoswap_control import NOVEL, TRAIN_NEG

    train = base.panel(training, 839801)
    raw = base.read(8398)
    np.testing.assert_array_equal(raw["train"], train["test"])
    positive = np.flatnonzero(train["kind"] == 0)
    extra = []
    for i in positive:
        text = TRAIN_NEG[train["group"][i]][train["language"][i]].format(
            sku=train["sku"][i] + 1
        )
        extra.append([*raw["train"][i, :3], text])
    extra = np.asarray(extra)
    test = truth()["test"]
    general = np.array([["", "", "", s] for pair in NOVEL for s in pair])
    if extra.shape != (384, 4) or general.shape != (72, 4):
        raise ValueError("Changed control panel")
    training = np.concatenate([raw["train"], extra, raw["ordinary"]])
    if set(map(tuple, training)) & set(map(tuple, np.concatenate([test, general]))):
        raise ValueError("Repeated evaluation example")
    fold = np.r_[train["group"], train["group"][positive], np.arange(120) % 24]
    if not np.all(np.bincount(fold) == 53):
        raise ValueError("Unequal training families")
    return {
        "run": 8410,
        "registration": REG,
        "sources": [PINS[8398]],
        "seed": 841002,
        "layout": "Additional domain negatives, novel triples and ordinary requests. Fold identifies training families only. Public mirror is the same request with exchanged events.",
    }, {
        "extra": extra,
        "test": test,
        "ordinary": general,
        "mirror": mirror(test),
        "fold": fold,
        "extraSign": raw["sign"][positive, 0],
    }


if __name__ == "__main__":
    io.save(file(8410, "data"), *report())

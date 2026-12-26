"""R8416. Cross the operation around a single quote with its need for history."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "0686eeb5fc646bafc4d9f7acb53cebc7cd7687f0"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8416, 8422) or label != NAMES[n - 8416]:
        raise ValueError("Invalid run or label")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwoquote-{label}.json"


def read(n):
    if n not in range(8416, 8422):
        raise ValueError("Invalid run")
    return io.load(file(n, NAMES[n - 8416]), PINS[n])


def actions(families, seed):
    rng = np.random.default_rng(seed)
    sku = 5 + rng.permutation(np.arange(24) % 4)
    rows = []
    for group, lang in product(range(24), range(2)):
        body, *operations, other = families[group][lang]
        payload, local = (t.format(sku=sku[group]) for t in (body, other))

        def render(op, text):
            return op.format(quote="“" + text + "”")

        texts = [render(op, payload) for op in operations]
        texts.extend([render(operations[0], local), payload, local])
        rows.extend((g, group, lang, t) for g, t in enumerate(texts))
    order = rng.permutation(len(rows))
    kind, g, language = np.array([row[:3] for row in rows])[order].T
    text = np.array([row[-1] for row in rows])[order]
    if len(text) != 336 or len(set(text)) != len(text):
        raise ValueError("Expected 336 distinct requests")
    return {"text": text, "kind": kind, "group": g, "language": language}


def parse(lines):
    outside, inside, quoted = [], [], []
    for line in lines:
        if not line.strip() or "\n" in line:
            raise ValueError("Expected one action on one line")
        if "“" not in line and "”" not in line:
            outside.append("[DIRECT]")
            inside.append(line)
            quoted.append(False)
            continue
        left, middle, right = line.partition("“")
        payload, close, end = right.partition("”")
        if (
            not (middle and close and payload)
            or line.count("“") != 1
            or line.count("”") != 1
        ):
            raise ValueError("Expected one complete quoted span")
        outside.append(left + "[…]" + end)
        inside.append(payload)
        quoted.append(True)
    return np.array(outside), np.array(inside), np.array(quoted)


def truth():
    from rtm_repair_memotwoquote_events import FAMILIES as sources
    from rtm_repair_memotwoquote_test import FAMILIES as cases

    result = actions(cases, 841602)
    names = ("K17", "M42")
    rows, meta = [], []
    for g, lang, flip, target, order in product(
        range(24), range(2), range(2), range(2), range(2)
    ):
        table = sources[g][lang]
        rows.append(
            [table[j].format(account=names[j ^ flip]) for j in (order, 1 - order)]
            + [table[2 + target], "."]
        )
        meta.append([g, lang, flip ^ target, flip ^ order])
    perm = np.random.default_rng(841602).permutation(len(rows))
    group, language, account, first = np.array(meta)[perm].T
    result.update(
        events=np.array(rows)[perm],
        eventGroup=group,
        eventLanguage=language,
        account=account,
        first=first,
    )
    return result


def report():
    from rtm_repair_memotwoquote_train import FAMILIES
    from rtm_repair_memotwoswap_data import mirror

    training = actions(FAMILIES, 841601)
    test = truth()
    train = training["text"]
    if set(train) & set(test["text"]):
        raise ValueError("Repeated complete request")
    actions_full = np.concatenate([train, test["text"]])
    outer, inner, quoted = parse(actions_full)
    # Every model comparison gets exactly the same strings, with a shared cache.
    bank, index = np.unique(
        np.stack([actions_full, outer, inner], 1).ravel(), return_inverse=True
    )
    return {
        "run": 8416,
        "registration": REG,
        "sources": [],
        "seeds": [841601, 841602],
        "layout": "384 event prefixes with a common terminal marker. 336 training and 336 held-out instructions, each encoded as full, outside, and inside view. No test labels or pairing supplied.",
    }, {
        "events": test["events"],
        "mirror": mirror(test["events"]),
        "bank": bank,
        "index": index.reshape(-1, 3),
        "quoted": quoted,
        "trainKind": training["kind"],
    }


if __name__ == "__main__":
    io.save(file(8416, "data"), *report())

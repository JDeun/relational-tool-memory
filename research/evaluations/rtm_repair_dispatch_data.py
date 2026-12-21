"""R6898. Bilingual tasks with disjoint train and evaluation tools."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "76ebecbaf3fec1bdcd46d814efd16ab09c130645"
SEEDS = (689801, 689802)
MODELS = ("qwen", "gemma")
SCALE = (0.05, 0.01)
SIGNS = np.array(list(product((-1, 1), repeat=2)), dtype=np.int8)
READERS = (
    "internal",
    "tangent",
    "route",
    "literal",
    "lexical",
    "off",
    "strong",
    "swap",
    "oracle",
)
PLACE = "State: pending"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-dispatch-{label}.json"


DEST = file(6898, "data")


def inputs():
    from rtm_repair_dispatch_en import EN
    from rtm_repair_dispatch_ko import KO
    from rtm_repair_dispatch_tools import DESCRIPTIONS, library

    task = np.array([EN, KO])
    if (
        task.shape != (2, 12, 2)
        or len(set(task.flat)) != 48
        or any("\n" in p or PLACE in p for p in task.flat)
    ):
        raise ValueError("Expected two questions per language and tool")
    prompt, route, pair, train = [], [], [], []
    for split, seed in enumerate(SEEDS):
        for i in np.random.default_rng(seed).permutation(48):
            edge, side, lang, version = np.unravel_index(i, (6, 2, 2, 2))
            ab = 6 * split + np.array([edge, (edge + 1) % 6])
            q = task[lang, ab[side], version]
            ask = (
                "Request: "
                + q
                + "\nIs the requested operation's option enabled?\nA. Enabled\nB. Disabled\nAnswer:"
                if lang == 0
                else "요청: "
                + q
                + "\n요청한 작업의 옵션이 켜져 있나요?\nA. 켜짐\nB. 꺼짐\n답:"
            )
            choose = (
                "Request: " + q + "\nWhich operation is requested?\nAnswer:"
                if lang == 0
                else "요청: " + q + "\n어떤 작업을 요청했나요?\n답:"
            )
            u, v = [], []
            for p, r in (ab, ab[::-1]):
                left, right = DESCRIPTIONS[p], DESCRIPTIONS[r]
                u.append(f"Option: {left}. {PLACE}\nOption: {right}. {PLACE}\n{ask}")
                v.append(f"A. {left}\nB. {right}\n{choose}")
            prompt.append(u)
            route.append(v)
            pair.append(ab)
            if not split:
                train.append(side)
    records, answers = library()
    if any(len(set(row.flat)) != 6 for row in answers):
        raise ValueError("Non-identifying response")
    if set(np.ravel(pair[:48])) & set(np.ravel(pair[48:])):
        raise ValueError("Tool overlap")
    return {
        "prompt": np.array(prompt),
        "route": np.array(route),
        "pair": np.array(pair),
        "train": np.array(train),
        "inputs": records,
        "outputs": answers,
    }


def literal(text, signs):
    a, b, c = str(text).split(PLACE)
    if tuple(signs) not in set(map(tuple, SIGNS)):
        raise ValueError("Expected two status signs")
    x, y = ("State: enabled" if v == 1 else "State: disabled" for v in signs)
    return a + x + b + y + c


def report():
    rule = io.load(
        io.ROOT / "rtm-autoresearch-6896-prefix-repair-historycap-policy.json",
        PINS[6896],
    )
    return {
        "run": 6898,
        "registration": REG,
        "sources": [PINS[6896]],
        "models": MODELS,
        "seeds": SEEDS,
        "scale": SCALE,
        "layout": "48 training and 48 unseen requests with two candidate orders. Only training request IDs have a target side. Both signs at all three stages are response encodings. Flip is the frozen history-dependent gate.",
    }, {**inputs(), "flip": rule["flip"]}


if __name__ == "__main__":
    io.save(DEST, *report())

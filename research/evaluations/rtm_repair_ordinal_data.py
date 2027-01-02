"""R6605. Matched permutations, constant words, changed applicability."""

from collections import Counter

import numpy as np
import rtm_repair_replica_data as prev

io = prev.io
PINS = prev.PINS
REG = "b8a2316239275f0d2eb94e2b1d6906606bddbce1"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ordinal-{label}.json"


DEST = file(6605, "data")


def suffix(lang, swap, cue):
    terms = (
        ("inspection priority", "order of mention"),
        ("점검 우선순위", "본문에 나온 순서"),
    )[lang]
    first, second = terms[swap], terms[1 - swap]
    word = (("first", "second"), ("첫 번째", "두 번째"))[lang][cue]
    if lang:
        return f"두 가지 기준 ({first}) ({second}) 중 {word} 기준에 따라 먼저 오는 기능을 고르세요."
    return f"The team has two criteria ({first}) ({second}) for ordering these checks. Apply the {word} criterion. Which behavior comes first?"


def grams(x):
    x = x.casefold()
    return Counter(x[k : k + 3] for k in range(len(x) - 2))


def report():
    a = io.load(prev.DEST, PINS[6587])
    rows = []
    indices = []
    languages = []
    for f, group in enumerate(prev.PAIRS):
        for j, pair in enumerate(group):
            text = pair[(f + j // 2) % 2]
            order = prev.base.notice.prompts(f, text, prev.base.tools)
            row = prev.prior_data.replace(
                np.array(order), prev.base.dev.ASK, prev.prior_data.EARLY
            )
            (ix,) = np.flatnonzero((a["current"] == row).all(-1))
            prefix = row[0].split("\n" + prev.prior_data.EARLY)[0]
            if "\n" in prefix:
                raise ValueError("Ambiguous prefix")
            block = np.array(
                [
                    [prefix + "\n" + suffix(j % 2, k, t) + "\n" for t in range(2)]
                    for k in range(2)
                ]
            )
            for x, y in block.T:
                if len(x) != len(y) or grams(x) != grams(y) or x == y:
                    raise ValueError("Surface feature imbalance")
            rows.append(block)
            indices.append(ix)
            languages.append(j % 2)
    table = np.stack(rows)
    rng = np.random.default_rng(660501)
    shuffled = rng.permutation(96)
    prompts = table.ravel()[shuffled]
    if len(set(prompts)) != 96 or set(prompts) & set(a["prefix"]):
        raise ValueError("Duplicated prompt")
    return {
        "run": 6605,
        "registration": REG,
        "sources": [PINS[6587]],
        "layout": "Prompts in shuffled order. Restore gives original ticket, criterion order and cue axes when indexing the prompt vector. Same issue texts as R6587 with unseen questions. No options.",
    }, {
        "prefix": prompts,
        "restore": np.argsort(shuffled).reshape(24, 2, 2),
        "ticket": np.array(indices),
        "language": np.array(languages),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

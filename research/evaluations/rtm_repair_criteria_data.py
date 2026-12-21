"""R6611. Transfer ordinal applicability to disjoint issues and a new question frame."""

import numpy as np
import rtm_repair_drift_data as prev
import rtm_repair_ordinal_data as old

io = prev.io
PINS = prev.PINS
REG = "bf6f60d8227d79c339cd61864148d5ad09c55372"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-criteria-{label}.json"


DEST = file(6611, "data")


def suffix(lang, swap, cue):
    terms = (
        ("inspection priority", "order of mention"),
        ("점검 우선순위", "본문에 나온 순서"),
    )[lang]
    first, second = terms[swap], terms[1 - swap]
    word = (("former", "latter"), ("앞의", "뒤의"))[lang][cue]
    if lang:
        return f"다음 두 항목 ({first}) ({second}) 가운데 {word} 항목을 적용하면 어떤 동작이 앞서나요?"
    return f"Consider both methods ({first}) ({second}) for this request. Under the {word} method, what comes before the other?"


def report():
    a = io.load(prev.DEST, PINS[6532])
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
                    [
                        [prefix + "\n" + fn(j % 2, k, t) + "\n" for t in range(2)]
                        for k in range(2)
                    ]
                    for fn in (old.suffix, suffix)
                ]
            )
            for x, y in block.transpose(0, 2, 1).reshape(-1, 2):
                if len(x) != len(y) or old.grams(x) != old.grams(y) or x == y:
                    raise ValueError("Surface feature imbalance")
            rows.append(block)
            indices.append(ix)
            languages.append(j % 2)
    table = np.stack(rows)
    rng = np.random.default_rng(661101)
    shuffled = rng.permutation(192)
    prompts = table.ravel()[shuffled]
    if len(set(prompts)) != 192 or set(prompts) & set(
        io.load(old.DEST, PINS[6605])["prefix"]
    ):
        raise ValueError("Duplicated prompt")
    return {
        "run": 6611,
        "registration": REG,
        "sources": [PINS[6532], PINS[6605]],
        "layout": "Prompts in shuffled order. Restore gives original ticket, wording, criterion order and cue axes when indexing the prompt vector. R6532 issues, disjoint from R6605 training. No options.",
    }, {
        "prefix": prompts,
        "restore": np.argsort(shuffled).reshape(24, 2, 2, 2),
        "ticket": np.array(indices),
        "language": np.array(languages),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

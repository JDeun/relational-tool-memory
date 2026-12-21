"""R6619. Separate templates and bodies for training and evaluation."""

import numpy as np
import rtm_repair_replica_data as held
import rtm_repair_tied_data as train
from rtm_repair_span_en import EN
from rtm_repair_span_ko import KO
from rtm_repair_span_train import TRAIN
from rtm_repair_tied_score import keys

io = held.io
PINS = held.PINS
prior_data = held.prior_data
REG = "dae5a177e99a22ffad4201a65bff780cef6c83ec"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-span-{label}.json"


DEST = file(6619, "data")


def make(src, n, questions):
    rows = io.load(src.DEST, PINS[n])
    _, language, pairs = keys(rows, src)
    count = len(questions[0])
    index = np.argsort(pairs.ravel())
    style = (rows["family"] + 2 * language) % count
    for f in range(6):
        for lang in range(2):
            block = (rows["family"] == f) & (language == lang)
            if len(set(style[block])) != 1 or set(
                2 * ((index[block] % 8) // 4) + index[block] % 2
            ) != {0, 1, 2, 3}:
                raise ValueError("Answer imbalance")
    q = np.array(questions)[language, style]
    output = []
    for role in range(2):
        changed = np.array(
            [
                [s.replace(prior_data.EARLY, t) for s in row]
                for t, row in zip(q[:, role], rows["current"], strict=True)
            ]
        )
        output.append(changed)
    prefix = []
    for block in [*output, rows["ordinary"]]:
        for first, second in block:
            a, sep, _ = first.partition("A. ")
            if not sep or not a.endswith("\n") or not second.startswith(a + sep):
                raise ValueError("Display boundary")
            prefix.append(a)
    if not (np.bincount(language * count + style) == 24 // count).all():
        raise ValueError("Unbalanced allocation")
    return dict(
        current=output[0],
        literal=output[1],
        family=rows["family"],
        language=language,
        style=style,
        prefix=np.array(prefix),
        **{k: rows[k] for k in ("ordinary", "defer", "neutral", "past")},
    )


def report():
    if len(set(np.asarray(TRAIN).flat) | set(np.asarray((EN, KO)).flat)) != 36:
        raise ValueError("Template collision")
    a = make(train, 6563, TRAIN)
    b = make(held, 6587, (EN, KO))
    b["prefix"] = np.concatenate([a["prefix"], b["prefix"]])
    if len(set(b["prefix"])) != 240:
        raise ValueError("Duplicate input")
    return {
        "run": 6619,
        "registration": REG,
        "sources": [PINS[6563], PINS[6587]],
        "layout": "Two consecutive 120-row blocks. In each, 48 priority, 48 literal and 24 general prompts without choices. Style and language are evaluation metadata only. Retain prior late questions and ordinary controls.",
    }, b


if __name__ == "__main__":
    io.save(DEST, *report())

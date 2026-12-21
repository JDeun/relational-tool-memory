"""R6655. Build counterbalanced options about the instruction only."""

import numpy as np
import rtm_repair_span_data as old
from rtm_repair_orderprobe_en import EN
from rtm_repair_orderprobe_ko import KO
from rtm_repair_orderprobe_options import ASK

io = old.io
PINS = old.PINS
REG = "d9015efa70aef7ea6cb18436b130374d4038ec5f"
SEED = 665501
BLOCKS = (old.TRAIN, (old.EN, old.KO), (EN, KO))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-orderprobe-{label}.json"


DEST = file(6655, "data")


def canonical():
    return np.concatenate([np.asarray(x).ravel() for x in BLOCKS])


def report():
    a = io.load(old.DEST, PINS[6619])
    text = canonical()
    if len(set(text)) != 68 or len(text) != 68:
        raise ValueError("Repeated instruction")
    for chunk, begin, end in [
        (a["prefix"][:96], 0, 12),
        (a["prefix"][120:216], 12, 36),
    ]:
        check = {s.strip().rsplit("\n", 1)[1] for s in chunk}
        if check != set(text[begin:end]):
            raise ValueError("Question mismatch")
    rows = []
    for block in BLOCKS:
        for (ask, p, q), pairs in zip(ASK, block, strict=True):
            for item in np.asarray(pairs).ravel():
                if any(t in item for t in ("\n", "A. ", "B. ")):
                    raise ValueError("Invalid boundary")
                rows.append(
                    [
                        f"{ask}\n{item}\nA. {left}\nB. {right}\nAnswer:"
                        for left, right in [(p, q), (q, p)]
                    ]
                )
    ix = np.random.default_rng(SEED).permutation(len(rows))
    return {
        "run": 6655,
        "registration": REG,
        "sources": [PINS[6619]],
        "seed": SEED,
        "layout": "Shuffled unlabelled questions. Both placements for comparison of inspection order with description order. Each question appears once, without ticket, original options or retrieval.",
    }, {"prompt": np.asarray(rows)[ix], "question": text[ix]}


if __name__ == "__main__":
    io.save(DEST, *report())

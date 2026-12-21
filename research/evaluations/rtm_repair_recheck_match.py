"""R6503. Match the 72 instruction training items with complete prompt reads."""

import numpy as np
import rtm_repair_directive_policy as p

io = p.io
PINS = p.PINS
REG = "930a382859a110ed85360a77f11cc531e6f6c1ad"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-recheck-{tag}.json"


DEST = file(6503, "match")


def locate(d, old, base):
    raw = np.concatenate((old["train_text"], old["text"], base["ordinary"]))
    result = []
    for text in d["items"][:72]:
        found = [
            j
            for j, pair in enumerate(raw)
            if all(text in q.split("\nA.")[0].splitlines() for q in pair)
        ]
        expected = (
            1 if text in [q.split("\nA.")[0] for q in base["ordinary"][:, 0]] else 4
        )
        if len(found) != expected:
            raise ValueError((text, len(found), expected))
        result.append(found[0])
    if len(set(result)) != 72:
        raise ValueError("Repeated development example")
    return np.array(result)


def report():
    d = io.load(p.data.DEST, PINS[6494])
    a = io.load(p.data.old.DEST, PINS[6480])
    b = io.load(p.data.old.previous.DEST, PINS[6462])
    ix = locate(d, a, b)
    output = []
    held = []
    for j, name in enumerate(p.probe.MODELS):
        current, old = p.packet(j, name)
        original = io.load(p.data.old.previous.file(6463 + j, name), PINS[6463 + j])
        rows = []
        for key in p.probe.FIELDS:
            earlier = (
                np.concatenate([old[key], original[key][-48:]])
                .astype(float)
                .reshape(216, 2, -1)
            )
            later = current[key][576:].astype(float).reshape(120, 2, -1)
            rows.append(np.concatenate([earlier[ix], later]).mean(1))
        scores, _, oof = p.predict(rows, d["train"].astype(float), d["fold"])
        output.append(scores)
        held.append(oof)
    return {
        "run": 6503,
        "registration": REG,
        "sources": [
            PINS[n] for n in (6462, 6463, 6464, 6480, 6481, 6482, 6494, 6495, 6496)
        ],
        "layout": "First complete development prompt per instruction and ordinary control, same training labels and folds as R6497. Scores per model for 96 held tickets plus 24 general rows.",
    }, {"index": ix, "scores": np.stack(output), "oof": np.stack(held)}


if __name__ == "__main__":
    io.save(DEST, *report())

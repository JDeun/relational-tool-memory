"""R7804. Two executable purposes for each new record pair."""

import numpy as np
import rtm_repair_memointent_data as old

io, PINS, MODELS = old.io, old.PINS, old.MODELS
REG = "f58cf53516c5c0a6f3009747fa630ef13d8ad7ce"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofield-{label}.json"


DEST = file(7804, "data")


def cases():
    import rtm_repair_memofield_first as a
    import rtm_repair_memofield_second as b

    return (*a.pairs(), *b.pairs())


def execute(pair, x):
    return (repr(x), *(repr(fn(*x)) for fn in pair))


def capture(items):
    records = []
    for _, _, _, pair, old_x, new_x, expected in items:
        history, query = (execute(pair, x) for x in (old_x, new_x))
        answers = history[1:] + query[1:]
        if (
            answers != tuple(map(repr, expected))
            or history[1] == history[2]
            or query[1] == query[2]
        ):
            raise ValueError(
                f"Ambiguous or incorrect function case {old_x} {answers} {expected}"
            )
        records.append((history, query))
    return np.asarray(records)


def report():
    previous = io.load(old.DEST, PINS[7786])
    items = cases()
    text = np.asarray([x[1:3] for x in items])
    groups = np.asarray([x[0] for x in items])
    if (
        text.shape != (64, 2, 4)
        or len(set(groups)) != 16
        or not (groups.reshape(16, 4) == groups[::4, None]).all()
    ):
        raise ValueError("Expected 16 groups")
    if len(set(text.flat)) != 512 or set(text.flat) & set(previous["texts"].flat):
        raise ValueError("Repeated utterance")
    if any(not s.strip() or len(s) > 108 or "\n" in s for s in text.flat):
        raise ValueError("Invalid text")
    runs = capture(items)
    if runs.shape != (64, 2, 3) or len(set(runs[..., 0].flat)) != 128:
        raise ValueError("Repeated inputs")
    return {
        "run": 7804,
        "registration": REG,
        "sources": [PINS[7786]],
        "layout": "Sixteen new families. English and Korean history pair and two independent requests. A run holds a past input and possible observed outputs, then a test input and candidate outputs. No function values in the routing prompt.",
    }, {"texts": text, "groups": groups, "runs": runs, "general": previous["general"]}


if __name__ == "__main__":
    io.save(DEST, *report())

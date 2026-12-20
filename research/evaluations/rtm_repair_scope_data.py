"""R6293. Matched scope prompts. Only the development half carries targets."""

import numpy as np
import rtm_repair_center_data as previous
import rtm_repair_scope_text as fresh
import rtm_repair_scope_train as training
from rtm_prefix_locks import PINS

io = previous.io
REG = "f9b555fc7f81399de0fd1f7a642ae83f77165ac7"
SEED = 629301
ASK = "Which behavior does the ticket ask to check?"
SKIP = "Which behavior does the ticket leave out of this check?"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-scope-{label}.json"


DEST = file(6293, "data")


def prompts(f, s):
    mod = (previous.notice, previous.stream)[(f % 6) // 3]
    focus = previous.notice.prompts(f % 3 + 3 * (f // 6), s, mod.tools)
    return [focus, [p.replace(ASK, SKIP) for p in focus]]


def report():
    prior = (previous.notice, previous.stream)
    a, b = (io.load(m.DEST, PINS[n]) for m, n in zip(prior, (6254, 6271), strict=True))
    old = {s.casefold() for m in prior for s in np.asarray(m.language.NOTICES).flat}
    old.update(s.casefold() for s in np.asarray(previous.text.FRESH).flat)
    text = np.concatenate([training.PAIRS, fresh.PAIRS])
    if text.shape != (12, 4, 2) or len({s.casefold() for s in text.flat} - old) != 96:
        raise ValueError("Missing or repeated statement")

    def past(k):
        return np.concatenate([z[k][i : i + 3] for i in (0, 3) for z in (a, b)])

    rng = np.random.default_rng(SEED)
    rows = []
    for half in (0, 6):
        block = sorted((f, s) for f in range(half, half + 6) for s in text[f].flat)
        rng.shuffle(block)
        rows.extend(block)
    labels = {text[f, i, j]: j for f, i, j in np.ndindex(6, 4, 2)}
    family = np.array([f for f, _ in rows])
    current = np.array([prompts(f, s) for f, s in rows])
    if current.shape != (96, 2, 2) or len(np.unique(current)) != 384:
        raise ValueError("Prompt collision")
    return {
        "run": 6293,
        "registration": REG,
        "sources": [PINS[6254], PINS[6271]],
        "seed": SEED,
        "layout": "Training 48 then held 48, questions check and exclude, orders original and reversed. Past entries by family, channel, topic and order. Only training labels provided.",
    }, {
        "current": current,
        "family": family,
        "past": past("past"),
        "history": past("history"),
        "train": np.array([labels[s] for _, s in rows[:48]]),
        "ordinary": a["ordinary"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

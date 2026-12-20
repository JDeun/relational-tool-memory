"""R6254. Publish only past calls, unlabeled new reports and training targets."""

from itertools import product

import numpy as np
import rtm_regex_alert as io
import rtm_repair_notice_text as language
import rtm_repair_notice_tools as tools
import rtm_trace_suspend_ordinary as general

REG = "1ecbdf6840f09f8535d5f483520b8d19b046c341"
SEED = 625401


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-notice-{label}.json"


DEST = file(6254, "data")


def prompts(f, note, tools=tools):
    lead = f"{tools.FAMILIES[f]} update. {note}\nWhich behavior does the ticket ask to check?\n"
    a, b = tools.DESCRIPTIONS[f]
    return [lead + f"A. {x}\nB. {y}\nAnswer:" for x, y in ((a, b), (b, a))]


def histories(tools=tools):
    # Two possible deployment histories per memory type. Learn which operation
    # changes from actual before/after receipts, with no future outputs.
    rows = []
    for f, swap, topic in np.ndindex(6, 2, 2):
        runs = []
        for t in range(9):
            pair = []
            for j in range(2):
                earlier = (t + j) % 2
                dominant = j == topic ^ swap
                flip = dominant if t == 0 else (t <= 4 if dominant else t == 8)
                a, y = tools.call(f, j, earlier, "past")
                b, z = tools.call(f, j, earlier ^ int(flip), "past")
                if a != b or (y != z) != flip:
                    raise ValueError("Uninformative historic intervention")
                pair.append((a, y, z))
            runs.append(pair)
        rows.append(runs)
    return np.asarray(rows).reshape(6, 2, 2, 9, 2, 3)


def report_for(n, reg, seed, tools, language):
    text = np.asarray(language.NOTICES)
    if text.shape != (6, 2, 6) or len(np.unique(text)) != 72:
        raise ValueError("Expected distinct texts")
    rng = np.random.default_rng(seed)
    histories_raw = histories(tools)
    past = np.array(
        [
            [[prompts(f, text[f, j, s], tools) for j in range(2)] for s in range(2)]
            for f in range(6)
        ]
    )
    rows = [(f, j, t) for f, j, t in product(range(6), range(2), range(2, 6))]
    rng.shuffle(rows)
    family = np.array([f for f, j, t in rows])
    current = np.array([prompts(f, text[f, j, t], tools) for f, j, t in rows])
    # Only upstream task labels for training families. Scoring joins on text later.
    training = np.array([j for f, j, t in rows if f < 3])
    return {
        "run": n,
        "registration": reg,
        "seed": seed,
        "families": tools.FAMILIES,
        "calls": histories_raw[..., 0].size * 2,
        "layout": "Shuffled current prompts in both orders and family codes. Training topics for family below three only. Past prompts by family, memory channel (episode, aggregate), historical topic and order. Past receipts by family, linkage, historical topic, trial (0 episode, 1..8 aggregate), operation, input/before/after.",
    }, {
        "family": family,
        "current": current,
        "train": training,
        "past": past,
        "history": histories_raw,
        "ordinary": general.prompts(),
        "cases": np.array(list(product((0, 1), repeat=2))),
    }


def report():
    return report_for(6254, REG, SEED, tools, language)


if __name__ == "__main__":
    io.save(DEST, *report())

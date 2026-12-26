"""R6413. Independent paired tickets, same six libraries and prompt format."""

import numpy as np
import rtm_repair_focus_data as base
import rtm_repair_reweight_text as language

io = base.io
REG = "c54c4d727e799970760ef954b65b8bd3433d6fa2"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-reweight-{tag}.json"


PINS = base.PINS
DEST = file(6413, "data")
SEED = 641301


def report():
    a = io.load(base.DEST, PINS[6394])
    if np.shape(language.PAIRS) != (6, 4, 2):
        raise ValueError("Ticket count")
    notes = sorted(
        (f, t) for f, group in enumerate(language.PAIRS) for pair in group for t in pair
    )
    prior = {
        t.casefold()
        for u in [base.language.PAIRS, base.language.PAST]
        for t in np.asarray(u).flat
    }
    if len(prior | {t.casefold() for _, t in notes}) != 120:
        raise ValueError("Repeated ticket")
    np.random.default_rng(SEED).shuffle(notes)
    current = np.array([base.notice.prompts(f, t, base.tools) for f, t in notes])
    defer = np.char.replace(current, base.dev.ASK, base.dev.SKIP)
    if (current == defer).any() or set(current.flat) & set(a["current"].flat):
        raise ValueError("Question overlap")
    return {
        "run": 6413,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[6394]],
        "layout": "New paired tickets without topic key or pair ordering. Both display orders for each question. Prior anchors and the inactive path controls reused.",
    }, {
        "current": current,
        "defer": defer,
        "family": np.array([f for f, _ in notes]),
        "past": a["past"],
        "ordinary": a["ordinary"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6384. Independent paired tickets, same six libraries and prompt format."""

import numpy as np
import rtm_repair_cause_data as base
import rtm_repair_transfer_channel as channel
import rtm_repair_transfer_text as language

io = channel.io
PINS = channel.PINS
DEST = channel.file(6384, "data")
SEED = 638401


def report():
    a = io.load(base.DEST, PINS[6364])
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
        "run": 6384,
        "registration": channel.REG,
        "seed": SEED,
        "sources": [PINS[6364]],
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

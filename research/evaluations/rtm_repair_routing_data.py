"""R6462. Independent paired tickets, same six libraries and prompt format."""

import numpy as np
import rtm_repair_focus_data as base
import rtm_repair_ordered_text as previous
import rtm_repair_priority_data as prior_data
import rtm_repair_routing_text as language

io = base.io
REG = "91d924a67c2b1006df912da1d884e6a7e20f2c41"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-routing-{tag}.json"


PINS = base.PINS
DEST = file(6462, "data")
SEED = 646201


def report():
    a = io.load(prior_data.DEST, PINS[6428])
    if np.shape(language.PAIRS) != (6, 4, 2):
        raise ValueError("Ticket count")
    notes = sorted(
        (f, t) for f, group in enumerate(language.PAIRS) for pair in group for t in pair
    )
    prior = {
        t.casefold()
        for u in [
            base.language.PAIRS,
            base.language.PAST,
            prior_data.prior.language.PAIRS,
            previous.PAIRS,
        ]
        for t in np.asarray(u).flat
    }
    if len(prior | {t.casefold() for _, t in notes}) != 216:
        raise ValueError("Repeated ticket")
    np.random.default_rng(SEED).shuffle(notes)
    current = np.array([base.notice.prompts(f, t, base.tools) for f, t in notes])
    current = prior_data.replace(current, base.dev.ASK, prior_data.EARLY)
    defer = prior_data.replace(current, prior_data.EARLY, prior_data.LATE)
    if (current == defer).any() or set(current.flat) & set(a["current"].flat):
        raise ValueError("Question overlap")
    return {
        "run": 6462,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[6428]],
        "layout": "New paired tickets without topic key or pair ordering. Both display orders for each question. Prior anchors and the inactive path controls reused.",
    }, {
        "current": current,
        "defer": defer,
        "family": np.array([f for f, _ in notes]),
        "neutral": a["neutral"],
        "past": a["past"],
        "ordinary": a["ordinary"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

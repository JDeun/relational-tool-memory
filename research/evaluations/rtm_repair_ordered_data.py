"""R6445. Independent paired tickets, same six libraries and prompt format."""

import numpy as np
import rtm_repair_focus_data as base
import rtm_repair_ordered_text as language
import rtm_repair_priority_data as prior_data

io = base.io
REG = "6ac5d7f39edea8eb145f96871b0a8e42cde1fdad"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ordered-{tag}.json"


PINS = base.PINS
DEST = file(6445, "data")
SEED = 644501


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
        ]
        for t in np.asarray(u).flat
    }
    if len(prior | {t.casefold() for _, t in notes}) != 168:
        raise ValueError("Repeated ticket")
    np.random.default_rng(SEED).shuffle(notes)
    current = np.array([base.notice.prompts(f, t, base.tools) for f, t in notes])
    current = prior_data.replace(current, base.dev.ASK, prior_data.EARLY)
    defer = prior_data.replace(current, prior_data.EARLY, prior_data.LATE)
    if (current == defer).any() or set(current.flat) & set(a["current"].flat):
        raise ValueError("Question overlap")
    return {
        "run": 6445,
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

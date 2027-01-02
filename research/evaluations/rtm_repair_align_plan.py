"""R6106. Expose copied field-to-message links, with no reference orientation."""

import numpy as np
import rtm_repair_source_plan as previous

REG = "4fe759124696c286e2cbdcc16c32969f742f667e"
fresh = previous.fresh
io = previous.io
PINS = previous.PINS
DEST = fresh.file(6106, "align-plan")


def orientation(cards, selected):
    cards = np.asarray(cards)
    idx = np.asarray(selected)
    if (
        cards.ndim != 3
        or cards.shape[1:] != (4, 2)
        or idx.shape != (len(cards),)
        or idx.dtype.kind not in "iu"
        or ((idx < 0) | (idx >= 4)).any()
    ):
        raise ValueError(
            "Expected four two-message copies and one inspection per group"
        )
    observed = cards[np.arange(len(cards)), idx, None]
    # Both copies must contain the same two distinct, nonempty labels.
    available = (cards != "").all(-1) & (cards[..., 0] != cards[..., 1])
    same = (cards == observed).all(-1)
    reversed_order = (cards == observed[..., ::-1]).all(-1)
    return np.where(
        available, np.where(same, 1, np.where(reversed_order, -1, 0)), 0
    ).astype(np.int8)


def report():
    a = io.load(fresh.DEST, PINS[6096])
    v = io.load(previous.DEST, PINS[6099])
    # Only the experiment generator can read the clean reference and hidden mask.
    history = a["messages"][None, :, :2]
    cards = np.where(
        v["corrupt"][:, None, :, None],
        history[:, :, None, ::-1],
        history[:, :, None, :],
    )
    return {
        "run": 6106,
        "registration": REG,
        "sources": [PINS[6096], PINS[6099]],
        "layout": "Each copy gives the two visible historical texts in its current field order. All readers inspect the same request. No clean reference, target, receipt or corruption indicator.",
    }, {
        "cards": cards,
        "selected": v["selected"][:, 0],
        "separate": v["separate"],
        "p": v["p"],
        "q": v["q"],
        "off": v["prob"][:, 3],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

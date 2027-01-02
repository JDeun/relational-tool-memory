"""R6587. Independent paired tickets, same six libraries and prompt format."""

import numpy as np
import rtm_repair_drift_data as latest
import rtm_repair_equivariant_data as last
import rtm_repair_focus_data as base
import rtm_repair_ordered_text as previous
import rtm_repair_priority_data as prior_data
import rtm_repair_routing_text as recent
import rtm_repair_tied_data as earlier
from rtm_repair_replica_en import EN
from rtm_repair_replica_general import GENERAL
from rtm_repair_replica_ko import KO

io = base.io
REG = "8204b5f49e9f333f72b6ac167f6c51cc9b4ec0a2"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-replica-{tag}.json"


PINS = base.PINS
DEST = file(6587, "data")
SEED = 658701
PAIRS = tuple((en[0], ko[0], en[1], ko[1]) for en, ko in zip(EN, KO, strict=True))


def report():
    a = io.load(prior_data.DEST, PINS[6428])
    if np.shape(PAIRS) != (6, 4, 2):
        raise ValueError("Ticket count")
    notes = sorted(
        (f, t) for f, group in enumerate(PAIRS) for pair in group for t in pair
    )
    prior = {
        t.casefold()
        for u in [
            base.language.PAIRS,
            base.language.PAST,
            prior_data.prior.language.PAIRS,
            previous.PAIRS,
            recent.PAIRS,
            last.PAIRS,
            latest.PAIRS,
            earlier.PAIRS,
        ]
        for t in np.asarray(u).flat
    }
    if len(prior | {t.casefold() for _, t in notes}) != 408:
        raise ValueError("Repeated ticket")
    np.random.default_rng(SEED).shuffle(notes)
    current = np.array([base.notice.prompts(f, t, base.tools) for f, t in notes])
    current = prior_data.replace(current, base.dev.ASK, prior_data.EARLY)
    defer = prior_data.replace(current, prior_data.EARLY, prior_data.LATE)
    if (current == defer).any() or set(current.flat) & set(a["current"].flat):
        raise ValueError("Question overlap")
    old = io.load(earlier.DEST, PINS[6563])
    ordinary = np.array(
        [
            [f"{q}\nA. {x}\nB. {y}\nAnswer:" for x, y in ((c, w), (w, c))]
            for q, c, w in GENERAL
        ]
    )

    def prefix(rows):
        xs = [s.partition("\nA. ")[0] for s in rows[:, 0]]
        if any("\nA. " not in s for s in rows[:, 0]) or not all(
            t.startswith(x + "\nA. ") for t, x in zip(rows[:, 1], xs, strict=True)
        ):
            raise ValueError("Missing or inconsistent option boundary")
        return xs

    def ask(rows, question):
        return prior_data.replace(rows, prior_data.EARLY, question)

    literal = ask(current, "Which behavior appears first in the wording of this note?")
    train = (
        prefix(old["current"])
        + prefix(ask(old["current"], "Which behavior is mentioned first in the text?"))
        + prefix(old["ordinary"])
    )
    test = (
        prefix(current)
        + prefix(ask(current, "Which check takes precedence for the team?"))
        + prefix(literal)
        + prefix(ordinary)
    )
    if len(set(train + test)) != 288 or set(ordinary.flat) & set(old["ordinary"].flat):
        raise ValueError("Question collision")
    gate = np.array([x + "\n" for x in train + test])
    return {
        "run": 6587,
        "registration": REG,
        "seed": SEED,
        "sources": [PINS[6428], PINS[6563]],
        "layout": "New paired tickets without topic key or pair ordering. Both display orders for each question. Fresh literal and ordinary questions. Gate prompts before choices: 120 development rows, then 48 priorities, 48 paraphrases, 48 literal-order and 24 new ordinary held rows.",
    }, {
        "current": current,
        "defer": defer,
        "family": np.array([f for f, _ in notes]),
        "neutral": a["neutral"],
        "past": a["past"],
        "ordinary": ordinary,
        "literal": literal,
        "prefix": gate,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

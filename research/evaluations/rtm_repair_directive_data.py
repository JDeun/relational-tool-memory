"""R6494. Construct bilingual action/report and general request probes."""

import numpy as np
import rtm_repair_intent_data as old
from rtm_repair_directive_en import EN
from rtm_repair_directive_ko import KO
from rtm_repair_directive_ordinary import ORDINARY

PINS = old.PINS
io = old.io
REG = "ef0d46d27b0e9e2dcc01626ac8fcd1022485afe5"
SEED = 649401
HELD = EN + KO
DEV = old.TRAIN + old.HELD
CHOICES = (
    "Choose a check using past repair experience",
    "Respond without applying past repair experience",
)
CUES = ("Which response is requested?", "Which response should be avoided?")


def file(n, key):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-directive-{key}.json"


DEST = file(6494, "data")


def format_pair(q, options):
    return [f"{q}\nA. {a}\nB. {b}\nAnswer:" for a, b in [options, options[::-1]]]


def make_test(rows, rng):
    samples = []
    for lang in range(2):
        ids = [i for i, t in enumerate(rows[:, 0]) if old.language(t) == lang]
        if len(ids) != 24:
            raise ValueError("Language imbalance")
        rng.shuffle(ids)
        for j, i in enumerate(ids):
            for question in sorted(HELD[12 * lang + j % 12]):
                prompt = old.previous.prior_data.replace(rows[i], old.ASK, question)
                samples.append((i, question, prompt))
    rng.shuffle(samples)
    index, text, ticket = zip(*samples, strict=True)
    instructions = sorted(set(text))
    if len(instructions) != 48:
        raise ValueError("Repeated directive")
    rng.shuffle(instructions)
    lookup = {s: i for i, s in enumerate(instructions)}
    return {
        "ticket": np.array(ticket),
        "index": np.array(index),
        "which": np.array([lookup[s] for s in text]),
    }, instructions


def report():
    a = io.load(old.previous.DEST, PINS[6462])
    rng = np.random.default_rng(SEED)
    if (
        np.shape(HELD) != (24, 2)
        or np.shape(DEV) != (24, 2)
        or np.shape(ORDINARY) != (24, 3)
    ):
        raise ValueError("Unexpected instruction count")
    dev_general = [s.split("\nA.")[0] for s in a["ordinary"][:, 0]]
    rows = []
    for i, ((act, rep), neutral) in enumerate(zip(DEV, dev_general, strict=True)):
        rows.extend([(i, act, 1), (i, rep, -1), (i, neutral, -1)])
    rng.shuffle(rows)
    fold, train, y = zip(*rows, strict=True)
    test, new = make_test(a["current"], rng)
    # Option position is independently randomized and can only be decoded by the grader.
    other = [
        format_pair(q, (r, w)[:: int(rng.choice((-1, 1)))]) for q, r, w in ORDINARY
    ]
    items = np.array([*train, *new, *(q for q, _, _ in ORDINARY)])
    if len({s.casefold().strip() for s in items}) != 144 or any(
        "\n" in q for q in items
    ):
        raise ValueError("Repeated or multiline item")
    checks = np.array(
        [[format_pair(f"Request: {s}\n{cue}", CHOICES) for s in items] for cue in CUES]
    )
    np.testing.assert_array_equal(np.bincount(test["which"]), np.full(48, 2))
    return {
        "run": 6494,
        "registration": REG,
        "sources": [PINS[6462]],
        "seed": SEED,
        "layout": "Per cue 72 training instructions then 48 distinct held instructions then 24 general questions, with both answer orders. Ticket order is independently shuffled, which indexes the 48 distinct held instructions. Only development labels included.",
    }, {
        "train": np.array(y),
        "fold": np.array(fold),
        "items": items,
        "check": checks,
        "ordinary": np.array(other),
        **test,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

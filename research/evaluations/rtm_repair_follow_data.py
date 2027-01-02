"""R6328. New held families and development histories without a held key."""

import numpy as np
import rtm_repair_follow_text as language
import rtm_repair_follow_tools as tools
import rtm_repair_offset_data as scope
from rtm_prefix_locks import PINS

io = scope.io
notice = scope.notice
stream = scope.stream
SEED = 632801
REG = "ca3b49a89bde3051359feb7bb38cf75766a2c6e5"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-follow-{label}.json"


DEST = file(6328, "data")


def report():
    a = io.load(scope.DEST, PINS[6304])
    s = io.load(stream.DEST, PINS[6271])
    past = np.array(
        [
            [[notice.prompts(f, t, tools) for t in r] for r in row]
            for f, row in enumerate(language.PAST)
        ]
    )
    records = notice.histories(tools)
    book = np.asarray(
        [tools.call(f, j, k, "past") for f, j, k in np.ndindex(6, 2, 2)]
    ).reshape(6, 2, 2, 2)
    if (book[:, :, 0, 1] == book[:, :, 1, 1]).any():
        raise ValueError("Non-identifying past")
    rows = sorted(
        (f, note) for f in range(6) for pair in language.PAIRS[f] for note in pair
    )
    if (
        len(rows) != 48
        or len(
            {t.casefold() for _, t in rows}
            | {t.casefold() for t in np.asarray(language.PAST).flat}
        )
        != 72
    ):
        raise ValueError("Duplicate or missing prompts")
    rng = np.random.default_rng(SEED)
    rng.shuffle(rows)
    current = np.asarray([notice.prompts(f, t, tools) for f, t in rows])
    if past.shape != (6, 2, 2, 2) or set(current.ravel()) & set(a["current"].ravel()):
        raise ValueError("Repeated prompts")
    return {
        "run": 6328,
        "seed": SEED,
        "registration": REG,
        "sources": [PINS[i] for i in (6271, 6304)],
        "families": tools.FAMILIES,
        "layout": "48 held prompts and 24 past statements with both option orders. Two possible past linkages per channel. No held labels or pair keys. English and Korean notes with English options.",
    }, {
        "current": current,
        "past": past,
        "family": np.asarray([f for f, _ in rows]),
        "book": book,
        "history": records,
        "ordinary": a["ordinary"],
        "cases": s["cases"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

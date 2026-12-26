"""R6304. New held families and development histories without a held key."""

import numpy as np
import rtm_repair_offset_text as language
import rtm_repair_offset_tools as tools
import rtm_repair_scope_data as scope
import rtm_repair_scope_score as previous
from rtm_prefix_locks import PINS

io = scope.io
notice = scope.previous.notice
stream = scope.previous.stream
SEED = 630401
REG = "87f2d2921d287d0a12d467b759f34188792eab6e"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-offset-{label}.json"


DEST = file(6304, "data")


def report():
    a = io.load(scope.DEST, PINS[6293])
    b = io.load(previous.DEST, PINS[6299])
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
    train = np.r_[a["train"], b["topic"]]
    observed = stream.recover(s, "learn_")
    np.testing.assert_array_equal(observed, s["learn_observed"])
    return {
        "run": 6304,
        "seed": SEED,
        "registration": REG,
        "sources": [PINS[i] for i in (6271, 6293, 6299)],
        "families": tools.FAMILIES,
        "layout": "48 held prompts and 24 past statements with both option orders. Two possible past linkages per channel. No held labels or pair keys. Development uses 96 old labels and seven observed outcomes per sequence.",
    }, {
        "current": current,
        "past": past,
        "family": np.asarray([f for f, _ in rows]),
        "book": book,
        "history": records,
        "ordinary": a["ordinary"],
        "cases": s["cases"],
        "train": train,
        "dev_family": a["family"],
        "dev_history": a["history"],
        "observed": observed,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

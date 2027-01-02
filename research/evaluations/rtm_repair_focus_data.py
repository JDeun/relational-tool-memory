"""R6394. New held families and development histories without a held key."""

from importlib.metadata import version

import numpy as np
import rtm_repair_focus_text as language
import rtm_repair_focus_tools as tools
import rtm_repair_follow_data as last
import rtm_repair_offset_data as scope
import rtm_repair_scope_data as dev
from rtm_prefix_locks import PINS

io = scope.io
notice = scope.notice
stream = scope.stream
SEED = 639400
REG = "2f261d3802603f051db6c4140edf52eb7dc7fec5"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-focus-{label}.json"


DEST = file(6394, "data")


def report():
    a = io.load(scope.DEST, PINS[6304])
    s = io.load(stream.DEST, PINS[6271])
    d = io.load(dev.DEST, PINS[6293])
    b = io.load(last.DEST, PINS[6328])
    past = np.array(
        [
            [[notice.prompts(f, t, tools) for t in r] for r in row]
            for f, row in enumerate(language.PAST)
        ]
    )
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
    defer = np.char.replace(current, dev.ASK, dev.SKIP)
    if (defer == current).any() or set(current.ravel()) & set(
        np.r_[d["current"].ravel(), b["current"].ravel()]
    ):
        raise ValueError("Question mismatch or overlap")
    return {
        "packages": {
            k: version(k)
            for k in (
                "networkx",
                "markdown-it-py",
                "click",
                "attrs",
                "pygments",
                "sympy",
            )
        },
        "run": 6394,
        "seed": SEED,
        "registration": REG,
        "sources": [PINS[i] for i in (6271, 6293, 6304, 6328)],
        "families": tools.FAMILIES,
        "layout": "48 held prompts and 24 past statements with both option orders. The past codebook identifies before/after changes. No held labels or pair keys. English and Korean notes with English options. Check and defer are separate. Prior 96 development topics only.",
    }, {
        "current": current,
        "defer": defer,
        "dev_family": a["dev_family"],
        "train": a["train"],
        "past": past,
        "family": np.asarray([f for f, _ in rows]),
        "book": book,
        "ordinary": a["ordinary"],
        "cases": s["cases"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())

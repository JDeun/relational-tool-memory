"""R6283. New sentences for six known tool pairs, with the answer column held back."""

from itertools import product

import numpy as np
import rtm_repair_center_text as text
import rtm_repair_notice_data as notice
import rtm_repair_stream_data as stream

io = notice.io
REG = "a1c1fd96c4014ff1a7d8566a9c8e4cbae72c8db6"
SEED = 628301


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-center-{label}.json"


DEST = file(6283, "data")


def format_note(f, s):
    library = (notice, stream)[f // 3].tools
    return notice.prompts(3 + f % 3, s, library)


def report():
    previous = {
        s.casefold()
        for m in (notice, stream)
        for s in np.asarray(m.language.NOTICES).flat
    }
    fresh = np.asarray(text.FRESH)
    if (
        fresh.shape != (6, 2, 4)
        or len({s.casefold() for s in fresh.flat} - previous) != 48
    ):
        raise ValueError("Repeated or missing notice")
    rows = [
        (f, format_note(f, fresh[f, j, t]))
        for f, j, t in product(range(6), range(2), range(4))
    ]
    np.random.default_rng(SEED).shuffle(rows)
    families, prompts = zip(*rows, strict=True)
    return {
        "run": 6283,
        "registration": REG,
        "seed": SEED,
        "layout": "Shuffled family index (prior notice held 0-2 then prior stream held 3-5) and both display orders only.",
    }, {"family": np.array(families), "current": np.asarray(prompts)}


if __name__ == "__main__":
    io.save(DEST, *report())

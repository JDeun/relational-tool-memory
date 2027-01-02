"""Local preparation of the two-question experiment. No target file or scoring."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_focusfit as training


def design():
    rng = np.random.default_rng(976301)
    return rng.permutation(8), rng.permutation(32).reshape(8, 4)


def build(rows):
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Need eight bilingual contexts")
    codes, layout = design()
    # The two reports vary on precisely one dimension. Their ordering is fixed
    # for both questions, and the materializer only exports the displayed text.
    pairs = []
    for c in codes:
        pivot = int(c) // 4
        fixed = (1 - (int(c) // 2) % 2) << pivot
        first = int(c) % 2 << (1 - pivot)
        pairs.append((2 + fixed + first, 2 + fixed + ((1 << (1 - pivot)) - first)))
    items = []
    for i in layout.ravel():
        context, question, lang = i // 4, i // 2 % 2, i % 2
        row = rows[context, lang]
        a, b = pairs[context]
        if row[a] == row[b] or row[0] == row[1]:
            raise ValueError("Need distinct questions and reports")
        items.append((row[question], row[a], row[b]))
    return np.asarray(items)


def prepare(folder):
    from rtm_repair_memodaydory_focusdata import ROWS

    panel = folder / "questions.npz"
    train = folder / "focus.npz"
    text = build(np.asarray(ROWS))
    if train.exists() or panel.exists():
        raise FileExistsError(folder)
    training.prepare(train)
    with panel.open("xb") as f:
        np.savez(f, text=text)
    print(io.sha(train), io.sha(panel))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

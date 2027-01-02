"""Blind text-only preparation for the new physical write test."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import materialize

TEST = 977101


def prepare(folder):
    from rtm_repair_memodaydory_boundwrite_cases import ROWS
    from rtm_repair_memodaydory_focusdata import ROWS as focus
    from rtm_repair_memodaydory_mistake_cases import ROWS as prior
    from rtm_repair_memodaydory_mistake_train import ROWS as training
    from rtm_repair_memodaydory_twostate_data import ROWS as earlier

    rows = np.asarray(ROWS)
    if any(
        np.intersect1d(rows, np.asarray(p)).size
        for p in (training, prior, focus, earlier)
    ):
        raise ValueError("An exact question or report was used before")
    text = materialize(rows, TEST)
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

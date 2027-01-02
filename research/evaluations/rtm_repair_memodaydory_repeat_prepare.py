"""Independent replication with the same field variation as toggle."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_mistake_prepare import design, materialize
from rtm_repair_memodaydory_repeat_cases import ROWS
from rtm_repair_memodaydory_toggle_cases import ROWS as prior
from rtm_repair_memodaydory_toggle_prepare import _prior_panels, variant

TEST = 980101


def prepare(folder):
    rows = np.asarray(ROWS)
    fresh = _sentences(rows)
    if (
        "" in fresh
        or len(fresh) != 96
        or any(fresh & _sentences(p) for p in (*_prior_panels(), prior))
    ):
        raise ValueError("Reused or blank sentence")
    codes, layout = design(TEST)
    text = np.asarray(
        [
            variant(line, int(codes[i // 4]), int(i % 2))
            for line, i in zip(materialize(rows, TEST), layout.ravel(), strict=True)
        ]
    )
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

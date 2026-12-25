"""Export a fresh text-only panel using the frozen marker convention."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_divide_cases import ROWS
from rtm_repair_memodaydory_mistake_prepare import design, materialize, targets
from rtm_repair_memodaydory_toggle_prepare import _prior_panels as _before_toggle
from rtm_repair_memodaydory_toggle_prepare import variant

__all__ = ["TEST", "checked_rows", "design", "prepare", "targets"]

TEST = 980301


def _prior_panels():
    from rtm_repair_memodaydory_repeat_cases import ROWS as repeat
    from rtm_repair_memodaydory_toggle_cases import ROWS as toggle

    return (*_before_toggle(), toggle, repeat)


def checked_rows():
    rows = np.asarray(ROWS)
    fresh = _sentences(rows)
    if (
        rows.shape != (8, 2, 6)
        or "" in fresh
        or len(fresh) != 96
        or any(fresh & _sentences(p) for p in _prior_panels())
    ):
        raise ValueError("Expected 96 distinct, previously unused sentences")
    return rows


def prepare(folder):
    codes, layout = design(TEST)
    records = materialize(checked_rows(), TEST)
    text = np.asarray(
        [
            variant(record, int(codes[i // 4]), int(i % 2))
            for record, i in zip(records, layout.ravel(), strict=True)
        ]
    )
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

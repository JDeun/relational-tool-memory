"""Export a disjoint, text-only panel with the original marker schedule."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_bridge_cases import ROWS
from rtm_repair_memodaydory_mistake_prepare import design, materialize, targets
from rtm_repair_memodaydory_recall_prepare import _prior_panels as _before_recall
from rtm_repair_memodaydory_toggle_prepare import variant

__all__ = ["TEST", "checked_rows", "design", "prepare", "targets", "variant"]

TEST = 981201


def _prior_panels():
    from rtm_repair_memodaydory_digit_cases import ROWS as digit
    from rtm_repair_memodaydory_recall_cases import ROWS as recall

    return (*_before_recall(), digit, recall)


def checked_rows():
    rows = np.asarray(ROWS)
    fresh = _sentences(rows)
    if (
        rows.shape != (8, 2, 6)
        or rows.dtype.kind != "U"
        or "" in fresh
        or len(fresh) != 96
        or any(fresh & _sentences(panel) for panel in _prior_panels())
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

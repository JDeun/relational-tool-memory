"""Export a fresh text-only panel with both surface markers mirrored."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_divide_prepare import _prior_panels as _before_divide
from rtm_repair_memodaydory_mistake_prepare import design, materialize, targets
from rtm_repair_memodaydory_recall_cases import ROWS
from rtm_repair_memodaydory_toggle_prepare import variant as _original_variant

__all__ = [
    "TEST",
    "checked_rows",
    "design",
    "prepare",
    "targets",
    "verify_retired_digit",
]

TEST = 980701
_MIRROR = {1: 2, 2: 1, 5: 6, 6: 5}


def variant(record, code, language):
    """Mirror only the marker side, leaving assignment and truth untouched."""
    return _original_variant(record, _MIRROR.get(code, code), language)


def _prior_panels():
    from rtm_repair_memodaydory_divide_cases import ROWS as divide

    return (*_before_divide(), divide)


def checked_rows():
    rows = np.asarray(ROWS)
    fresh = _sentences(rows)
    if (
        rows.shape != (8, 2, 6)
        or rows.dtype.kind != "U"
        or "" in fresh
        or len(fresh) != 96
        or any(fresh & _sentences(p) for p in _prior_panels())
    ):
        raise ValueError("Expected 96 distinct, previously unused sentences")
    return rows


def verify_retired_digit():
    """Optional extra disjointness check, only after the digit panel is sealed."""
    from rtm_repair_memodaydory_digit_cases import ROWS as retired

    if _sentences(checked_rows()) & _sentences(retired):
        raise ValueError("Overlap with the retired digit panel")
    return True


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

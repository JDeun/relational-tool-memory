"""Export one text-only training or validation panel for the slope pilot."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_bridge_prepare import _prior_panels as _before_bridge
from rtm_repair_memodaydory_mistake_prepare import design, materialize, targets
from rtm_repair_memodaydory_slope_cases import TRAIN, VALIDATION
from rtm_repair_memodaydory_toggle_prepare import variant

__all__ = ["SEEDS", "checked_rows", "design", "prepare", "targets"]

SEEDS = (984101, 984201)
PANELS = (TRAIN, VALIDATION)


def _prior_panels():
    from rtm_repair_memodaydory_bridge_cases import ROWS as bridge

    return (*_before_bridge(), bridge)


def checked_rows(i):
    if type(i) is not int or i not in (0, 1):
        raise ValueError("Use panel 0 for training or 1 for validation")
    rows = np.asarray(PANELS[i])
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Expected eight bilingual scenarios")
    items = _sentences(rows)
    if (
        "" in items
        or len(items) != rows.size
        or items & _sentences(PANELS[1 - i])
        or any(items & _sentences(old) for old in _prior_panels())
    ):
        raise ValueError(
            "Expected 96 distinct sentences disjoint from all other panels"
        )
    return rows


def prepare(folder, i):
    """Materialize the original marker schedule without exporting labels or seeds."""
    rows = checked_rows(i)
    seed = SEEDS[i]
    codes, layout = design(seed)
    records = materialize(rows, seed)
    text = np.asarray(
        [
            variant(record, int(codes[slot // 4]), int(slot % 2))
            for record, slot in zip(records, layout.ravel(), strict=True)
        ]
    )
    path = Path(folder) / "questions.npz"
    with path.open("xb") as handle:
        np.savez(handle, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), int(sys.argv[2]))

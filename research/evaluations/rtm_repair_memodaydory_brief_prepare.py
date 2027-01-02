"""Check the numeric-first bilingual panel against fourteen earlier panels."""

import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_brief_cases import ROWS

TEST = 979801


def _prior_panels():
    from rtm_repair_memodaydory_agree_cases import ROWS as agree
    from rtm_repair_memodaydory_boundwrite_cases import ROWS as bounded
    from rtm_repair_memodaydory_contrast_cases import ROWS as contrast
    from rtm_repair_memodaydory_equal_cases import ROWS as equal
    from rtm_repair_memodaydory_focusdata import ROWS as focus
    from rtm_repair_memodaydory_formula_cases import ROWS as formula
    from rtm_repair_memodaydory_holdback_cases import ROWS as holdback
    from rtm_repair_memodaydory_isolate_cases import ROWS as isolate
    from rtm_repair_memodaydory_mistake_cases import ROWS as prior
    from rtm_repair_memodaydory_mistake_train import ROWS as training
    from rtm_repair_memodaydory_pulse_cases import ROWS as pulse
    from rtm_repair_memodaydory_route_cases import ROWS as route
    from rtm_repair_memodaydory_twostate_data import ROWS as earlier
    from rtm_repair_memodaydory_unit_cases import ROWS as unit

    return (
        training,
        prior,
        bounded,
        focus,
        earlier,
        pulse,
        route,
        contrast,
        agree,
        isolate,
        holdback,
        unit,
        equal,
        formula,
    )


def checked_rows():
    rows = np.asarray(ROWS)
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Expected eight bilingual situations")
    fresh = _sentences(rows)
    if "" in fresh or len(fresh) != rows.size:
        raise ValueError("Blank or repeated language item")
    for panel in _prior_panels():
        if fresh & _sentences(panel):
            raise ValueError("Earlier language item reused")
    return rows


def prepare(folder):
    import rtm_regex_alert as io
    from rtm_repair_memodaydory_mistake_prepare import materialize

    text = materialize(checked_rows(), TEST)
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

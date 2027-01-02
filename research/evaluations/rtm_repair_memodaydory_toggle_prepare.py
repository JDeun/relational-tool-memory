"""Prepare a bilingual panel with surface variation shared by both questions."""

import re
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_agree_prepare import _sentences
from rtm_repair_memodaydory_brief_prepare import _prior_panels as _before_brief
from rtm_repair_memodaydory_toggle_cases import ROWS

TEST = 980001
_QUANTITY = re.compile(r"(?<![\w.+-])([1-9][0-9]*) (min|ms|s|cm)(?![A-Za-z0-9_/])")
_PREFIX = ("Report: ", "보고서: ")


def _prior_panels():
    from rtm_repair_memodaydory_brief_cases import ROWS as brief

    return (*_before_brief(), brief)


def checked_rows():
    rows = np.asarray(ROWS)
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Expected eight bilingual situations")
    fresh = _sentences(rows)
    if "" in fresh or len(fresh) != rows.size:
        raise ValueError("Blank or repeated language item")
    if any(fresh & _sentences(panel) for panel in _prior_panels()):
        raise ValueError("Earlier language item reused")
    return rows


def _increment(report, language):
    match = _QUANTITY.search(report)
    if (
        match is None
        or report.startswith(_PREFIX)
        or re.findall(r"\d+", report) != [match[1]]
    ):
        raise ValueError("Expected one unmodified positive integer and unit")
    before, after = match.span(1)
    return _PREFIX[language] + report[:before] + str(int(match[1]) + 1) + report[after:]


def variant(record, code, language):
    """Apply the registered surface change without consulting the question."""
    if code not in range(8) or language not in (0, 1):
        raise ValueError("Unknown panel code or language")
    question, a, b = record
    if code in (1, 6):
        a = _increment(a, language)
    elif code in (2, 5):
        b = _increment(b, language)
    return question, a, b


def prepare(folder):
    import rtm_regex_alert as io
    from rtm_repair_memodaydory_mistake_prepare import design, materialize

    records = materialize(checked_rows(), TEST)
    codes, layout = design(TEST)
    # Allocate after editing so fixed-width Unicode arrays cannot truncate a prefix.
    text = np.asarray(
        [
            variant(record, int(codes[slot // 4]), int(slot % 2))
            for record, slot in zip(records, layout.ravel(), strict=True)
        ]
    )
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

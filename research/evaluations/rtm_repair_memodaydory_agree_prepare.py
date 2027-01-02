"""Check the new panel and export only displayed text for the paired worker."""

import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_agree_cases import ROWS

TEST = 978301


def _sentences(panel):
    return {
        re.sub(r"\W+", "", unicodedata.normalize("NFKC", s).casefold())
        for s in np.asarray(panel).flat
    }


def checked_rows():
    from rtm_repair_memodaydory_boundwrite_cases import ROWS as bounded
    from rtm_repair_memodaydory_contrast_cases import ROWS as contrast
    from rtm_repair_memodaydory_focusdata import ROWS as focus
    from rtm_repair_memodaydory_mistake_cases import ROWS as prior
    from rtm_repair_memodaydory_mistake_train import ROWS as training
    from rtm_repair_memodaydory_pulse_cases import ROWS as pulse
    from rtm_repair_memodaydory_route_cases import ROWS as route
    from rtm_repair_memodaydory_twostate_data import ROWS as earlier

    rows = np.asarray(ROWS)
    if rows.shape != (8, 2, 6) or rows.dtype.kind != "U":
        raise ValueError("Expected eight bilingual situations")
    fresh = _sentences(rows)
    if "" in fresh or len(fresh) != rows.size:
        raise ValueError("Blank or repeated language item")
    for panel in (training, prior, bounded, focus, earlier, pulse, route, contrast):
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

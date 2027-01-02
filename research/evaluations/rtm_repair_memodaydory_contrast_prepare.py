"""Produce a fresh 64-row bilingual tool panel without transmitting labels."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_mistake_prepare import materialize

TEST = 978001


def prepare(folder):
    from rtm_repair_memodaydory_boundwrite_cases import ROWS as previous
    from rtm_repair_memodaydory_contrast_cases import ROWS
    from rtm_repair_memodaydory_focusdata import ROWS as focus
    from rtm_repair_memodaydory_mistake_cases import ROWS as prior
    from rtm_repair_memodaydory_mistake_train import ROWS as training
    from rtm_repair_memodaydory_pulse_cases import ROWS as pulse
    from rtm_repair_memodaydory_route_cases import ROWS as route
    from rtm_repair_memodaydory_twostate_data import ROWS as earlier

    rows = np.asarray(ROWS)
    for panel in (training, prior, previous, focus, earlier, pulse, route):
        if np.intersect1d(rows, np.asarray(panel)).size:
            raise ValueError("Earlier language item reused")
    text = materialize(rows, TEST)
    path = folder / "questions.npz"
    with path.open("xb") as f:
        np.savez(f, text=text)
    print(path.name, io.sha(path))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))

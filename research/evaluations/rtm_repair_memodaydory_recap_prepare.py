"""Extract only the historical input and option, with no output in the prompt."""

import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_probe_call as calls
from rtm_repair_memodaydory_probe_prepare import HISTORY, arrangement

PRIOR = "rtm-dory2-probe-d310eacf6"


def history(root):
    rows = calls.load(root / PRIOR / "history.json", HISTORY, False)
    if set(rows) != set(calls.ids(False)):
        raise ValueError("Missing prior intervention")
    return rows


def render(rows):
    flip, layout = arrangement()
    panels = []
    for sample in (0, 1):
        panel = []
        for k in layout.ravel():
            tool = int(k // 4)
            question = calls.SPECS[tool]["questions"][int(k // 2 % 2)][int(k % 2)]
            reports = []
            for j in (0, 1):
                item = rows[tool, sample, j ^ int(flip[tool])]
                reports.append(
                    f"{item['tool']}, {item['option']}. Now: {item['input']}."
                )
            panel.append([question, *reports])
        panels.append(panel)
    text = np.asarray(panels)
    if (
        text.shape != (2, 32, 3)
        or text.dtype.kind != "U"
        or np.any(text[:, :, 1] == text[:, :, 2])
    ):
        raise ValueError("Need two text-only panels")
    return text


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    p = folder / "questions.npz"
    text = render(history(folder.parent))
    with p.open("xb") as f:
        np.savez_compressed(f, text=text)
    print(p.name, io.sha(p))

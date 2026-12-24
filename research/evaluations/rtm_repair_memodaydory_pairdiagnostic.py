"""Post-score diagnostic on the conflict pilot, not a new measured arm."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_adaptive import ARMS, draws

DIGEST = "9e43e404ac70a4366f1aa34253d01e280135acfc117b51fc05dc77b5565e7af4"


def report(path):
    raw = io.load(path / "adaptive.json", DIGEST)
    flip, layout, _ = draws()
    np.testing.assert_array_equal(layout, raw["layout"])
    ordered = (
        raw["scores"]
        .reshape(2, 4, 32)[:, :, np.argsort(layout.ravel())]
        .reshape(2, 4, 8, 2, 2)
    )
    actual = flip[:, None, None] == np.arange(2)
    same = ((ordered[..., 0] > 0) == (ordered[..., 1] > 0)).sum((-1, -2))
    counts = [
        ((ordered - factor * ordered.mean(-1, keepdims=True) > 0) == actual)
        .sum((-3, -2, -1))
        .tolist()
        for factor in (0, 0.5, 1)
    ]
    np.testing.assert_array_equal(
        counts[0], json.loads((path / "scores.json").read_text())["hits"][:2]
    )
    return {
        "source": DIGEST,
        "arms": ARMS,
        "sameAnswer": same.tolist(),
        "hits": counts,
        "description": "Post-score exploration. Hit counts at output mean removal 0, 0.5, 1 by loop and arm.",
    }


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True))

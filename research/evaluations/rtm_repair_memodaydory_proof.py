"""Cross-check the pilot from the original R9267 edge generator and raw timings."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodayfocuspair_data import edges
from rtm_repair_memodayfocuspair_panel import _labels

DIGEST = "bd8bf177f7eeb5aa4f831eee0e2e71aa5e2b8af6e5fcfb55ce4721d003982e2e"


def replay(folder):
    data = io.load(folder / "pilot.json", DIGEST)
    saved = json.loads((folder / "scores.json").read_text())
    layout = _labels(edges(974901), 974901)
    y = layout[[16, 22, 25, 31], :2].ravel()
    eq = np.testing.assert_array_equal
    eq(y, saved["target"])
    hits = (data["pred"] > 0) == y.reshape(2, 8)
    eq(hits.sum((-1, -2)), saved["hits"])
    pair = y[::2] != y[1::2]
    eq(hits.reshape(2, 5, 8, 2)[:, :, pair].sum((-1, -2)), saved["varying"])
    cost = data["ns"].astype(float).mean(-1) / (8 * 1e6)
    np.testing.assert_allclose(cost, saved["msPerItem"], atol=1e-10, rtol=0)
    eq(data["peak"].max(-1) / 1048576, saved["peakMiB"])
    eq((data["peak"] - data["baseline"]).max(-1) / 1048576, saved["incrementMiB"])
    np.testing.assert_array_equal(hits[:, [2, 3, 4]], np.repeat(hits[:, :1], 3, axis=1))
    return {
        "secondsPerCorrect": (cost * 16 / 1000 / hits.sum((-1, -2))).tolist(),
        "equalCorrectness": True,
    }


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), sort_keys=True, allow_nan=False))

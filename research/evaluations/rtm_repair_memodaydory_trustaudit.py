"""Repeat the SQLite capture and check the frozen decision and interval tables."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_trustcheck import check
from rtm_repair_memodaydory_trustscore import paths


def audit(folder, digest, source):
    bank, raw, seal = paths(folder, digest, source)
    summary = json.loads((folder / "scores.json").read_text())
    if summary["seal"] != digest:
        raise ValueError("Wrong sealed table")
    metrics = {k: np.array(v) for k, v in summary["metrics"].items()}
    result = check(bank, raw, seal, metrics)
    np.testing.assert_array_equal(result["passed"], metrics["passed"])
    np.testing.assert_array_equal(result["sourceHits"], metrics["sourceHits"])
    np.testing.assert_array_equal(
        metrics["rescued"] - metrics["harmed"], metrics["mean"][3] - metrics["mean"][2]
    )
    np.testing.assert_array_equal(
        metrics["changedPicks"],
        (seal["pick"][1] != seal["pick"][0]).sum(-1).mean((1, 3)),
    )
    return result


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])),
            sort_keys=True,
            allow_nan=False,
        )
    )

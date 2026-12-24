"""Independent verification of the post-seal Dory SQL modulation study."""

import json
import sys
from pathlib import Path

import numpy as np
from rtm_repair_memodaydory_modcheck import check
from rtm_repair_memodaydory_modscore import load_sealed


def audit(folder, digest, source):
    bank, raw, seal = load_sealed(folder, digest, source)
    report = json.loads((folder / "scores.json").read_text())
    if report["seal"] != digest:
        raise ValueError("Different seal")
    scores = {k: np.asarray(v) for k, v in report["metrics"].items()}
    proof = check(bank, raw, seal, scores)
    np.testing.assert_array_equal(proof["improved"], scores["improved"])
    np.testing.assert_array_equal(proof["internal"], scores["internal"])
    np.testing.assert_array_equal(scores["language"].sum(-1), scores["mean"])
    return proof


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])),
            sort_keys=True,
            allow_nan=False,
        )
    )

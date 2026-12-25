"""Post hoc description of already graded signs, without fitting new decisions."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_sprout_study as study


def audit(folder, feature, fitted, response):
    table = json.loads((folder / "scores.json").read_text())
    if not table["parity"]["passed"] or table["response"] != response:
        raise ValueError("Unverified response")
    receipt, (_, _, ref, _, truth, data, _) = study.inspect(folder, feature, fitted)
    later, _ = study._raw(folder, response, receipt["delta"])
    rows = data["rows"]
    y = truth.ravel()[rows]
    same = y[:, ::2] == y[:, 1::2]
    orig = study._ordered(ref["margin"][:8], rows) > 0
    joint = data["joint"]
    end = study.read(study._ordered(later["h1"][:, 1], rows), data["weight"])
    accept = ((joint > 0) & (end > 0)) | ((joint < 0) & (end < 0))
    hit = np.where(accept, joint > 0, orig) == y
    if hit.sum(axis=1).tolist() != table["metrics"]["arms"]["write"]["scenarioHits"]:
        raise ArithmeticError("Inconsistent prior scores")
    # This majority is purely a comparator. It never affects the inference path.
    count = y.sum(axis=1)
    prior = 2 * (y.sum() - count) > (y.size - y.shape[1])
    compare = {
        "embedding": data["level"],
        "joint": joint,
        "noWriteLayer1": data["late"],
        "writeLayer1": end,
    }
    aligned = {k: int(((v > 0) == prior[:, None]).sum()) for k, v in compare.items()}
    i, j = np.indices(y.shape)
    groups = {
        "english": j % 4 < 2,
        "korean": j % 4 >= 2,
        "quantity": j < 4,
        "category": j >= 4,
        "same": same.repeat(2, axis=1),
        "different": (~same).repeat(2, axis=1),
        "early": accept,
        "replay": ~accept,
    }
    for idx, k in enumerate(("api", "mcp", "library", "framework")):
        groups[k] = i // 2 == idx
    for idx in range(8):
        groups[str(idx)] = i == idx
    old = orig == y
    by = {
        name: {
            "rows": int(g.sum()),
            "hits": int((g & hit).sum()),
            "fix": int((g & hit & ~old).sum()),
            "loss": int((g & old & ~hit).sum()),
        }
        for name, g in groups.items()
    }
    return {
        "priorHits": int((prior[:, None] == y).sum()),
        "matchesTrainingMajority": aligned,
        "grouped": by,
        "relationHits": int(((data["relation"] > 0) == same).sum()),
        "postHoc": True,
        "response": response,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            audit(Path(sys.argv[1]), *sys.argv[2:]), sort_keys=True, allow_nan=False
        )
    )

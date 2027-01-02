"""Grade sealed discrete predictions without access to weights or activations."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_ladder_pass as job
from rtm_repair_memodaydory_ladder_metrics import score
from rtm_repair_memodaydory_ladder_train import labels


def read_seal(folder):
    digests = {
        line.split()[1]: line.split()[0]
        for line in (folder / "outputs.sha256").read_text().splitlines()
    }
    path = folder / "decisions.json"
    if job.io.sha(path) != digests["decisions.json"]:
        raise ValueError("Unexpected predictions")
    obj = json.loads(path.read_text())
    a = np.asarray(obj["bits"])
    if (
        a.shape != (8, len(job.ARMS), 24)
        or a.dtype != np.bool_
        or obj != job.discrete(a, digests["trace.json"])
    ):
        raise ValueError("Unexpected provenance or shape")
    return a, digests["trace.json"]


def evaluate(folder):
    a, _ = read_seal(folder)
    y = labels(folder.parent)
    arms = {name: a[:, i].reshape(8, 6, 2, 2) for i, name in enumerate(job.ARMS)}
    m = score(arms, y, job.CONTROLS)
    # Independent flat traversal of all 8 x 24 rows. Both languages refer
    # to one observation, and display order is the actual setting order.
    for arm, name in enumerate(job.ARMS):
        by = [0] * 8
        both = gains = losses = 0
        for t in range(8):
            for c in range(6):
                for lang in range(2):
                    pair = True
                    for k in range(2):
                        row = 4 * c + 2 * lang + k
                        match = bool(a[t, arm, row] == y[t, c, k])
                        reference = bool(a[t, 0, row] == y[t, c, k])
                        by[t] += int(match)
                        gains += int(reference and not match)
                        losses += int(match and not reference)
                        pair = pair and match
                    both += int(pair)
        v = m["arms"][name]
        if (by, sum(by), both, gains, losses, [sum(by) - i for i in by]) != (
            v["byTool"],
            v["hits"],
            v["both"],
            v["gains"],
            v["losses"],
            v["omissions"],
        ):
            raise ArithmeticError("Indexing disagreement")
    return {
        "registration": job.capture.REG,
        "trainOnly": True,
        "actualObservations": int(y.size),
        "pairsWithChanges": int((y[:, :, 0] != y[:, :, 1]).sum()),
        "metrics": m,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(Path(sys.argv[1])), sort_keys=True, allow_nan=False))

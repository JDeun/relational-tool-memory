"""Continue a fresh R6673/74 capture before its timestamped digest is published.

Only run after the capturing process exits successfully. For archived results
prefer rtm_repair_crossbody_run.py, which requires the committed pins directly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_crossbody_run as crossed


def validate(name, root):
    n = crossed.cap.MODELS[name]
    path = crossed.cap.path(root, n, name)
    fixed = crossed.cap.span.path(root, n - 53, name)
    if crossed.io.sha(fixed) != crossed.PINS[n - 53]:
        raise ValueError("Changed reference")
    digest = crossed.io.sha(path)
    meta = json.loads(path.read_text())
    source = json.loads(fixed.read_text())
    if (
        meta["run"] != n
        or meta["name"] != name
        or meta["registration"] != crossed.REG
        or meta["sources"] != [crossed.PINS[6672], crossed.PINS[n - 53]]
        or meta["revision"] != source["revision"]
        or meta["question"] != source["question"]
        or digest != crossed.PINS.get(n, digest)
    ):
        raise ValueError("Inconsistent capture provenance")
    a = crossed.io.load(path, digest)
    if (
        a["logits"].shape != (3600, 2)
        or a["askLogits"].shape != (2, 96, 2, 2)
        or a["middle_mean"].shape[0] != 1752
        or any(not np.isfinite(x).all() for x in a.values())
    ):
        raise ValueError("Incomplete capture")
    return n, digest


def continue_capture(name, model, root, out):
    n, digest = validate(name, root)
    print("input", n, digest, flush=True)
    # A fresh timestamped archive has no committed digest yet. Bind it in this
    # process only. The second stage rechecks it and publishes it in sources.
    crossed.PINS.setdefault(n, digest)
    crossed.run(name, model, root, out)


if __name__ == "__main__":
    continue_capture(sys.argv[1], *(Path(s) for s in sys.argv[2:]))

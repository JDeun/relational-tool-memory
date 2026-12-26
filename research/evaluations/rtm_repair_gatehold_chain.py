"""Join a finished R6736/37 capture to locked readers before publication.

For reproduction with the archived inputs, use rtm_repair_gatehold_run directly.
"""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_gatehold_run as run


def validate(name, root, *, source=6735, tag="gatehold", reg=run.REG, count=104):
    ref = run.cap.MODELS[name] - 63
    n = source + 1 + ref - 6673
    path = root / f"rtm-autoresearch-{n}-prefix-repair-{tag}-{name}.json"
    fixed = run.cross.cap.path(root, ref, name)
    if run.io.sha(fixed) != run.PINS[ref]:
        raise ValueError("Reference digest")
    digest = run.io.sha(path)
    meta = json.loads(path.read_text())
    prior = json.loads(fixed.read_text())
    if (
        meta["run"] != n
        or meta["name"] != name
        or meta["registration"] != reg
        or meta["sources"] != [run.PINS[ref], run.PINS[source]]
        or meta["revision"] != prior["revision"]
        or meta["question"] != prior["question"]
        or digest != run.PINS.get(n, digest)
    ):
        raise ValueError("Capture provenance")
    a = run.io.load(path, digest)
    if (
        a["logits"].shape != (1536, 2)
        or a["ask_logits"].shape != (count, 2, 2)
        or a["middle_mean"].shape[0] != 768
        or any(not np.isfinite(x).all() for x in a.values())
    ):
        raise ValueError("Incomplete capture")
    return n, digest


def resume(name, model, root, out):
    n, digest = validate(name, root)
    print("input", n, digest, flush=True)
    run.PINS.setdefault(n, digest)
    run.run(name, model, root, out)


if __name__ == "__main__":
    resume(sys.argv[1], *(Path(s) for s in sys.argv[2:]))

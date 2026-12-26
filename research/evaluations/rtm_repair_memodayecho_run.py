"""R8499/8500. Protect against an observable echo of the archive."""

import sys
from functools import partial
from pathlib import Path

import numpy as np
import rtm_repair_memodayecho_data as data
import rtm_repair_memodaythird_run as common
import rtm_repair_memodayveto_run as original
from rtm_repair_memodayecho_grade import ARMS


def matches(d):
    """Check equality without access to a cache flag or unqueried receipt."""
    archived = d["h"][np.arange(len(d["sku"])), d["sku"]]
    extra = d["extra"][0]
    if not np.array_equal(extra >= 0, d["selected"][0]):
        raise ValueError("Missing or unallocated response")
    return (extra == archived).reshape(128, 64)


def capture(tail, tok, d, device, archive, fitted, *, model):
    return original.capture(
        tail, tok, d, device, archive, fitted, model=model, echo=matches(d)
    )


def run(name, path, root, out, device="cuda", dataset=data, base=8497):
    common.run(
        name,
        path,
        root,
        out,
        device,
        dataset,
        base,
        capture_fn=partial(capture, model=dataset.MODELS.index(name)),
        arms=ARMS[:19] + ARMS[25:],
        layout="Three readers of six decisions, no write and three reset decisions. For each reader and reset, a true flag uses three diagnostics. Order: guarded rule, earlier rule, accept if different from archive, confidence only. Scores as R8490. Codes: guarded, always, two. Restored decisions recorded for internal path.",
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

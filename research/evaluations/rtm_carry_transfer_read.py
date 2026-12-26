"""R2057. Frozen R2026 on 2B for the previously scored R2044 panel."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_delivery_surrogate_frozen as panel
import rtm_carry_transfer_size as size
import torch

LOCK = "2968955482ce4e8e9cbffb4c41c567ae6a3a3781ee06c97258b8b6b8200dd39f"
PATH = size.WEIGHTS.with_name("rtm-autoresearch-2057-size-read.npz")


def inputs():
    assert panel.sha(panel.features.PATH) == LOCK
    doc = panel.read(panel.features.PATH)
    panel.features.audit(doc)
    x, _, _, valid = panel.features.batch(doc)
    loc, inverse = panel.unique(doc, x, x, valid)
    assert len(loc) == 52463 and int(valid.sum()) == 85211
    return x[valid][loc], inverse, valid


@torch.no_grad()
def run(path):
    w, d = size.params()
    x, _, _ = inputs()
    with torch.enable_grad():
        reader = size.net.Reader(path)
    before = reader.base.net.ordinary()
    checks = size.model.prior.audit(reader, x[:: len(x) // 16][:16], w)
    doc = {
        "source": np.array(LOCK),
        "revision": np.array(size.REVISION),
        "weights": np.array(size.LOCK),
        "divisor": np.array(d),
        "scale": np.array(reader.scale[False]),
        "checks": np.array(list(checks.values())),
    }
    for kind in ("internal", "relationOff"):
        t = perf_counter()
        score = (
            torch.cat([size.model.read(reader, v, kind, w) for v in x.split(256)]) / d
        )
        assert score.shape == (len(x),) and score.isfinite().all()
        assert bool(score.any()) == (kind == "internal")
        doc[kind] = score.numpy()
        print(kind, len(x), perf_counter() - t, flush=True)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc["ordinary"] = np.array([6, 0])
    return doc


if __name__ == "__main__":
    torch.set_num_threads(4)
    with size.active():
        result = run(Path(sys.argv[1]))
    with Path(sys.argv[2]).open("xb") as f:
        np.savez_compressed(f, **result)

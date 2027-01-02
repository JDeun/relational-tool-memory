"""R8020. Exclude a tool if either expression matches an older implementation."""

from pathlib import Path

import numpy as np
import rtm_repair_memowitnessbudget_policy as budget
import rtm_repair_memowitnessoverlap_index as index

io, PINS = budget.io, budget.PINS
REG = "da8056a0a02d4ce51ae0f769e719ebb08ffb0d69"


def file(n, label):
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memowitnessoverlap-{label}.json"
    )


DEST = file(8020, "policy")


def masks(train, prior):
    if any(v.shape != (64, 2) or v.dtype.kind != "b" for v in (train, prior)) or np.any(
        train & ~prior
    ):
        raise ValueError("Train matches must be a subset of prior matches")
    keep = np.stack([np.ones(64, bool), ~train.any(1), ~prior.any(1)])
    if not keep.any(1).all():
        raise ValueError("No tools left")
    return {
        "keep": keep,
        "count": keep.sum(1),
        "fields": keep.reshape(3, 16, 4).any(2).sum(1),
    }


def report():
    data = index.indicators()
    here = Path(index.__file__)
    paths = [
        here,
        *[here.with_name(name) for pair in index.SOURCES.values() for name in pair],
    ]
    return {
        "run": 8020,
        "registration": REG,
        "sources": [PINS[n] for n in index.SOURCES],
        "files": {p.name: io.sha(p) for p in paths},
        "layout": "Formula syntax after positional renaming. Mark matches against R7822 and the union of nine earlier panels. Keep rows for all tools, neither formula seen in training, neither formula seen in any prior panel.",
    }, {**data, **masks(**data)}


if __name__ == "__main__":
    io.save(DEST, *report())

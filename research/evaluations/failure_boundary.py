"""Equal boundary hint for explicit estimation. No new fitted data."""

import json

import numpy as np
from failure_direct import Direct, _cells
from failure_trial import record
from failure_world import exam, training


def infer(model, past, query):
    cells = _cells(past[:, :, :4])

    def count(section):
        code = (3 * cells + past[:, :, 4, None])[:, section]
        return (
            np.eye(12, dtype=np.uint8)[code]
            .sum(1, dtype=np.int64)
            .reshape(len(past), 12, 4, 3)
        )

    early = count(slice(0, 18))
    late = count(slice(18, None))
    target = _cells(query)
    stationary, full = model._segment(early + late, target)
    changed, short = model._segment(late, target)
    gap = stationary - changed - model._segment(early)
    w = 1 / (1 + np.exp(-gap))
    p = w[:, None] * full + (1 - w[:, None]) * short
    return p[:, :, None, None] * model.emission, None


def trial(split):
    model = Direct(training(split)[0])
    e = exam(split)
    return record(e.public, e.tool, lambda past, q: infer(model, past, q))


if __name__ == "__main__":
    print(
        json.dumps(
            {s: trial(s) for s in ("a", "b")},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

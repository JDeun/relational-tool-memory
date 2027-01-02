"""R6142. Generate an audit tape of first-field interventions and report noise."""

from itertools import product

import numpy as np
import rtm_repair_vote_plan as plan

data = plan.data
io = plan.io
PINS = plan.PINS
DEST = plan.file(6142, "vote-observe")


def report():
    a = io.load(plan.DEST, PINS[6141])
    pairs = data.data.identical.pairs()
    raw = np.array(
        [
            [data.call(pairs[k], r, x, 4, 0) for x in a["query"][:3]]
            for k, r, _ in data.CONDITIONS
        ]
    )
    out = {"receipt": raw}
    for i, src in enumerate(plan.SOURCES):
        errors = np.array(list(product((False, True), repeat=len(set(src)))))
        weights = np.array(
            [
                [
                    float(rate ** int(m.sum()) * (1 - rate) ** int((~m).sum()))
                    for m in errors
                ]
                for rate in plan.RATES
            ]
        )
        reported = (raw[:, None] == "") ^ errors[None, :, src]
        # Convert a field result to support for the first candidate at this site.
        support = reported == a["expected"][:, 0, None, :3]
        row = (support[:, :, None] == a["bits" + str(i)]).all(-1)
        if not (row.sum(-1) == 1).all():
            raise ValueError("Expected exactly one path")
        np.testing.assert_allclose(weights.sum(-1), 1)
        for key, val in {
            "error": errors,
            "weight": weights,
            "report": reported,
            "row": row.argmax(-1),
        }.items():
            out[key + str(i)] = val
    return {
        "run": 6142,
        "registration": plan.REG,
        "source": PINS[6141],
        "layout": "Environment-only observations. Same-source errors share a bit, not necessarily the raw first-field result. Weights depend on true rather than assumed noise. No policy may read this tape before purchase.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())

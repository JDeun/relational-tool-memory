"""R8455. Commit causal predictions before reconstructing hidden stream labels."""

import numpy as np
import rtm_repair_memodayblind_data as data
from rtm_repair_memodayflow_bayes import estimate

ARMS = (
    "full",
    "probeOnly",
    "outcomeOnly",
    "neither",
    "external",
    "direct",
    "reset",
    "wrong",
    "off",
    "archived",
    "static",
    "probesBayes",
    "fullBayes",
)


def report():
    public = data.read(8452)
    p = data.panel(public)
    forecast = estimate(p, *data.TEST[2:])
    days = [p["h"][np.arange(len(p["item"])), p["item"]]]
    days.extend(forecast[name].argmax(1) for name in ("static", "noFeedback", "filter"))
    both = []
    for run in (8453, 8454):
        raw = data.read(run)
        if (
            raw["logits"].shape != (3, 8192, 9, 4)
            or not np.isfinite(raw["logits"]).all()
        ):
            raise ValueError("Invalid responder panel")
        both.append(
            np.stack(
                [np.column_stack([rep.argmax(-1), *days]) for rep in raw["logits"]]
            )
        )
    return {
        "run": 8455,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8452, 8453, 8454)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": "Backbone, training seed, then stream-major predictions, one order at a time. Prior is the probability of high retention before the current two replies. The reference filter knows test transition and retention rates.",
    }, {"choice": np.stack(both).astype(np.int8), **forecast}


if __name__ == "__main__":
    data.io.save(data.file(8455, "policy"), *report())

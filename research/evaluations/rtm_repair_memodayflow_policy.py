"""R8449. Commit causal predictions before reconstructing hidden stream labels."""

import numpy as np
import rtm_repair_memodayflow_data as data
from rtm_repair_memodayflow_bayes import estimate

ARMS = (
    "internal",
    "external",
    "learnedDirect",
    "reset",
    "noFeedback",
    "wrong",
    "noEpisode",
    "noRelation",
    "frozen",
    "off",
    "archived",
    "static",
    "probesBayes",
    "fullBayes",
)


def report():
    public = data.read(8446)
    p = data.panel(public)
    forecast = estimate(p, *data.TEST[2:])
    days = [p["h"][np.arange(len(p["item"])), p["item"]]]
    days.extend(forecast[name].argmax(1) for name in ("static", "noFeedback", "filter"))
    both = []
    for run in (8447, 8448):
        raw = data.read(run)
        if raw["logits"].shape != (8192, 10, 4) or not np.isfinite(raw["logits"]).all():
            raise ValueError("Invalid responder panel")
        both.append(np.column_stack([raw["logits"].argmax(-1), *days]))
    return {
        "run": 8449,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8446, 8447, 8448)],
        "models": data.MODELS,
        "arms": ARMS,
        "layout": "Stream-major predictions, one order at a time. Prior is the probability of high retention before the current two replies. The reference filter knows test transition and retention rates.",
    }, {"choice": np.stack(both).astype(np.int8), **forecast}


if __name__ == "__main__":
    data.io.save(data.file(8449, "policy"), *report())

"""R8901. Choose whether to mask a report using only previous experience."""

import numpy as np
import rtm_repair_memodayridgegate_data as old
import rtm_repair_memodayvalve_data as live
import rtm_repair_memodayvalvebound_data as data
from rtm_repair_memodayridgegate_fit import group


def choose(obs, weight):
    confidence = weight[group(obs)]
    if confidence.shape != (64,) or not ((confidence >= 0) & (confidence <= 1)).all():
        raise ValueError("Expected confidence in the chosen source")
    apply = (confidence >= 2 / 3).astype(np.int64)
    return {"confidence": confidence, "apply": apply, "uniform": np.array(apply.mean())}


def report():
    return {
        "run": 8901,
        "registration": data.REG,
        "sources": [data.PINS[k] for k in (8880, 8894)],
        "layout": "Use report filtering for an old-group probability at least two thirds. Uniform is its marginal under an equal-size random allocation.",
    }, choose(live.read(8894), old.read(8880)["weight"])


if __name__ == "__main__":
    data.io.save(data.file(8901, "policy"), *report())

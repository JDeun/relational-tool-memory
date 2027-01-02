"""R8581. Audit measured responses against the frozen first-seed predictions."""

import numpy as np
import rtm_repair_memodaylatency_data as data
import rtm_repair_memodayrank_data as prior
from rtm_repair_memodayprofile_policy import audit


def report():
    panel = data.read(8577)
    prior_pred = prior.read(8574)["prediction"]
    ref = np.stack(
        [prior_pred[j, 0, list(cols)] for j, cols in enumerate(data.INDICES)]
    )
    checks = [audit(panel, data.read(8579 + j), r) for j, r in enumerate(ref)]
    matches, valid = map(np.stack, zip(*checks, strict=True))
    return {
        "run": 8581,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8574, 8577, 8579, 8580)],
        "arms": data.ARMS,
        "indices": data.INDICES,
        "settings": data.SETTINGS,
        "layout": "Count matches with first seed by model, workload, reader. A 99.9 percent minimum applies to each cell.",
    }, {"matches": matches, "valid": valid, "reference": ref}


if __name__ == "__main__":
    data.io.save(data.file(8581, "policy"), *report())

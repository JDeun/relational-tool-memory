"""R8952. Check matched paths and early stops before scoring new questions."""

import numpy as np
import rtm_repair_memodaynewexit_data as data
from rtm_repair_memodaybudgetexit_policy import verify_paths


def report():
    obs, ep = data.read(8948), data.read(8949)
    preds = [
        verify_paths(ep, data.read(8950 + m), obs[name + "_coef"].shape[1])
        for m, name in enumerate(data.MODELS)
    ]
    return {
        "run": 8952,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8948, 8952)],
        "layout": "Decisions by model, path, policy and request. Same validation as R8945 except no old decisions exist for the new panel.",
    }, {"pred": np.stack(preds)}


if __name__ == "__main__":
    data.io.save(data.file(8952, "policy"), *report())

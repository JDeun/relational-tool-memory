"""R8730. Freeze observed dates before joining the old targets."""

import numpy as np
import rtm_repair_memodaybytes_data as data
import rtm_repair_memodaydefer_data as prior
from rtm_repair_memodaybytes_check import verify_trace


def report():
    public, ep = data.read(8726), data.read(8727)
    choices = []
    for i, name in enumerate(data.MODELS):
        raw = data.read(8728 + i)
        verify_trace(public, ep, raw, name)
        if (raw["peak"] > np.asarray(data.LIMITS)[None, :, None]).any():
            raise ValueError("Exceeded limit")
        choices.append(raw["pred"].reshape(5, 2, 4, 256))
    return {
        "run": 8730,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8723, 8726, 8727, 8728, 8729)],
        "arms": data.ARMS,
        "limits": data.LIMITS,
        "layout": "Frozen dates and preregistered references. Model, method, capacity, visit, notice. All cache and database counts independently checked.",
    }, {
        "responses": np.stack(choices),
        "expected": prior.read(8723)["expected"][:, list(data.COLUMNS)],
    }


if __name__ == "__main__":
    data.io.save(data.file(8730, "policy"), *report())

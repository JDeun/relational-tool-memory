"""R8740. Freeze dates from chronological runs before joining labels."""

import numpy as np
import rtm_repair_memodaydefer_data as old
import rtm_repair_memodayorder_data as data
from rtm_repair_memodaybytes_check import _access
from rtm_repair_memodayorder_check import verify_trace
from rtm_repair_memodayorder_plan import canonical


def lock(raw, public, ep, i):
    name = data.MODELS[i]
    visits = public["visits"]
    counters = (
        "calls",
        "checks",
        "active",
        "commits",
        "hits",
        "misses",
        "evictions",
        "used",
        "peak",
    )
    work = verify_trace(public, ep, {k: raw[k][:4] for k in counters}, name)
    # The lexical and disabled readers also keep exactly eight bytes per key.
    for k in counters:
        for arm in (4, 5):
            np.testing.assert_array_equal(raw[k][arm], raw[k][3])
    work = np.concatenate([work, work[3:4].copy(), work[3:4]])
    work[4, :, :, 1:] = 0
    observations = np.stack([canonical(v, visits) for v in raw["pred"]]).reshape(
        6, 3, 4, 256
    )
    return observations, work


def report():
    public, ep = data.read(8736), data.read(8737)
    rows = [lock(data.read(8738 + i), public, ep, i) for i in range(2)]
    baseline = data.prior.read(8730)["expected"]
    disabled = []
    batches, _ = _access(public, ep)
    swap = old.prior.read(8702)["swap"]
    for i in range(2):
        logits = old.prior.read(8704 + i)["off"][:, :2]
        fav = (logits + logits[swap]).argmax(-1)
        out = baseline[i, 0].copy()
        for k, batch in enumerate(batches):
            phase = k // 32
            out[phase, batch] = ep["dates"][
                public["orders"][phase, batch] // 4, fav[batch]
            ]
        disabled.append(out)
    return {
        "run": 8740,
        "registration": data.REG,
        "sources": [
            data.PINS[n] for n in (8702, 8704, 8705, 8730, 8736, 8737, 8738, 8739)
        ],
        "layout": "Canonical predictions and matched references. Work in chronological order: misses, tokens and forwards.",
    }, {
        "expected": np.concatenate([baseline, np.stack(disabled)[:, None]], axis=1),
        "observed": np.stack([v[0] for v in rows]),
        "work": np.stack([v[1] for v in rows]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8740, "policy"), *report())

"""R8611. Lock metered requests against the decisions committed at R8604."""

import numpy as np
import rtm_repair_memodayjoule_data as data
from rtm_repair_memodayprofile_verify import _integers


def compare(raw, ref, j):
    cols = list(data.COLUMNS[j])
    days = ref["prediction"][j, 0, cols]
    masks = ref["mask"][j, 0, cols]
    order = _integers(raw["timedOrder"], (32, 8), 32)
    expected_order = np.random.default_rng(858404).permutation(np.arange(256) % 32)
    np.testing.assert_array_equal(order.ravel(), expected_order)
    expected = days[:, np.arange(256), order.ravel()]
    actual = (
        _integers(raw["timedPred"], (32, 4, 8), 8).transpose(1, 0, 2).reshape(4, 256)
    )
    chosen = raw["timedMask"]
    if chosen.shape != (32, 4, 8) or chosen.dtype != bool:
        raise ValueError("Unexpected reread flags")
    chosen = chosen.transpose(1, 0, 2).reshape(4, 256)
    return np.stack(((expected != actual).sum(-1), (masks != chosen).sum(-1)))


def report():
    ref = data.prior.read(8604)
    mismatch = np.stack([compare(data.read(8609 + j), ref, j) for j in range(2)])
    return {
        "run": 8611,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8604, 8609, 8610)],
        "columns": data.COLUMNS,
        "arms": data.ARMS,
        "layout": "Count response and second-view discrepancies against first-seed decisions before pricing a correct answer.",
    }, {"mismatch": mismatch, "valid": ~mismatch.any(1)}


if __name__ == "__main__":
    data.io.save(data.file(8611, "policy"), *report())

"""R8597. Match the measured outputs to frozen, first-seed dual decisions."""

import numpy as np
import rtm_repair_memodaypack_data as data


def check(raw, reference, earlier):
    for k in ("timedOrder", "plan"):
        np.testing.assert_array_equal(raw[k], earlier[k], strict=True)
    if reference.shape != (22, 256, 32) or raw["timedPred"].shape != (32, 4, 8):
        raise ValueError("Invalid reference or timing data")
    chosen = reference[[17, 17, 16, 16]][:, np.arange(256), raw["timedOrder"].ravel()]
    target = chosen.reshape(4, 32, 8).transpose(1, 0, 2)
    mismatch = (target != raw["timedPred"]).sum((0, 2))
    split = (raw["timedPred"][:, ::2] != raw["timedPred"][:, 1::2]).sum((0, 2))
    return target, mismatch, split


def report():
    pred = data.prior.read(8588)["prediction"]
    checked = [
        check(data.read(8595 + j), pred[j, 0], data.prior.read(8586 + j))
        for j in (0, 1)
    ]
    out = {
        k: np.stack(rows)
        for k, rows in zip(
            ("expected", "mismatch", "splitMismatch"),
            zip(*checked, strict=True),
            strict=True,
        )
    }
    return {
        "run": 8597,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8586, 8587, 8588, 8595, 8596)],
        "arms": data.ARMS,
        "layout": "Reference decisions from R8588 arm 17 twice then 16 twice. Check schedule against the prior measured panel.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8597, "policy"), *report())

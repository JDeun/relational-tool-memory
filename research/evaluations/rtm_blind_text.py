"""R6019. Send only shuffled unlabeled role records to the readers."""

import numpy as np
import rtm_blind_calibration as calibration
import rtm_blind_culture as culture
import rtm_blind_nature as nature
import rtm_target_text as old

REG = "22de96eb8a6b53632fb8febb0a2a83dd4b359c33"
io = old.io
DEST = old.old.data.file(6019, "blind-text")


def order():
    return np.random.default_rng(601901).permutation(128)


def report():
    groups = calibration.PAIRS, culture.PAIRS, nature.PAIRS
    if tuple(map(len, groups)) != (16, 24, 24):
        raise ValueError("Wrong split")
    z = np.concatenate(groups)
    if (
        z.shape != (64, 2)
        or len(np.unique(z)) != 128
        or np.intersect1d(z, old.old.clauses()).size
        or np.intersect1d(z, [old.plain.PAIRS, old.neg.PAIRS]).size
    ):
        raise ValueError("Repeated phrase")
    records = np.array([f"Component: {x}\nRole:" for x in z.flat])
    return {
        "run": 6019,
        "registration": REG,
        "axes": "New actor phrases in random order, no channel labels or evaluation key.",
    }, {"records": records[order()]}


if __name__ == "__main__":
    io.save(DEST, *report())

"""Descriptive language slices, wording sensitivity, and disposition of reports."""

import json

import numpy as np
import rtm_repair_memobranchrisk_policy as risk
import rtm_repair_memomentor_data as p
import rtm_repair_memoplaceone_data as place
from rtm_repair_memodispute_score import outcomes


def slices(h, z, score):
    a = outcomes(h["actions"], z["reply"])
    full = ((a == z["target"][None, :, :, None]) | ~z["keep"][..., None]).all(2)
    np.testing.assert_array_equal(full.sum(1), score["counts"])
    # All four potentially loose phrasings were identified before opening the
    # six policies. They stay in the primary score. Group 8 starts Korean.
    loose = (z["kind"] == 6) & np.isin(z["group"], (3, 6, 8, 11))
    if loose.sum() != 4:
        raise ValueError("Expected four wording cautions")
    columns = [0, 1, 2, 6, 7, 8, 10, 33]
    groups = z["group"] < 8, z["group"] >= 8, ~loose
    result = np.stack([full[:, select].sum(1)[:, columns] for select in groups])
    np.testing.assert_array_equal(result[0] + result[1], score["counts"][:, columns])
    return result


def disposition(h, reply):
    # Report agreement is a scoring label only. Policies never receive it.
    shares = np.zeros((2, 2, 3))
    mi, wi = np.indices((2, 128))
    for env, old, fresh, correct in np.ndindex(2, 4, 2, 2):
        reported = reply ^ (1 - correct)
        use = h["route"][env, mi, wi, old, fresh, reported, 0]
        branches = np.stack(
            (use == 0, use == 1 + reported, use == 2 - reported), axis=2
        )
        shares[env] += h["mass"][env, old, fresh, correct] * branches.mean(1)
    np.testing.assert_allclose(shares.sum(2), 1, atol=1e-12, rtol=0)
    return shares


def report():
    z = p.io.load(p.file(8234, "score"), p.PINS[8234])
    q = p.io.load(place.file(8243, "score"), p.PINS[8243])
    a = p.io.load(p.file(8233, "policy"), p.PINS[8233])
    b = p.io.load(place.file(8242, "policy"), p.PINS[8242])
    r = p.io.load(risk.DEST, p.PINS[8251])
    return {
        "slices": "EN/KO/without four loose wordings. By model then slot/prior/output/noHistory/noCheck/off/nearest/wrong.",
        "four": slices(a, z, z).tolist(),
        "single": slices(b, z, q).tolist(),
        "routes": "By change rate and model then skip/follow/reverse. Expected path shares, not correctness.",
        "shares": disposition(r, z["reply"]).tolist(),
    }


if __name__ == "__main__":
    print(json.dumps(report()))

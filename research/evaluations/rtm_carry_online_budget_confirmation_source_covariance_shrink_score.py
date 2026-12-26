"""R5766. Hold the status policy fixed across all readouts and verify past-only weights."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_covariance_holdout_score as held
import rtm_carry_online_budget_confirmation_source_covariance_shrink as diagnostic

score = held.score
DEST = score.path(5766, "holdout_shrink")
REG = "255e5aaafcbf402d65f7d2992277a4d74786cae5"
LOCK = "1dff2a5a1dd7506b3a1c931beac1621eebad87aa1177af47f639b51ddf5f782f"
KEYS = (
    "run",
    "registration",
    "inputDigest",
    "sources",
    "arms",
    "required",
    "names",
    "seeds",
    "flows",
    "margin",
    "fee",
)


def report():
    score.source.prev.verify(held.DEST, LOCK)
    raw = {}
    doc = {
        "run": 5766,
        "registration": REG,
        "inputDigest": LOCK,
        "sources": diagnostic.SOURCES,
        "arms": diagnostic.ARMS,
        "required": diagnostic.REQUIRED,
        "names": score.BONES,
        "seeds": held.check.live.SEEDS,
        "flows": held.data.REPOS,
        "margin": score.MARGIN,
        "fee": score.loss.FEE,
        "axes": {
            "G/V/meanTrust": "model seed source",
            "loss": "model seed arm",
            "difference": "other arm minus online hidden cost",
            "history": "indices in descending completion order",
        },
    }
    keys = ("forecasts", "y", "start", "duration", "ids", "history")
    with np.load(held.DEST.with_suffix(".npz")) as f:
        np.testing.assert_array_equal(f["arms"], diagnostic.metrics.ARMS)
        np.testing.assert_array_equal(f["flows"], held.data.REPOS)
        for name in held.data.REPOS:
            result, arrays = diagnostic.evaluate(*(f[name + "_" + key] for key in keys))
            doc[name] = result
            raw.update({name + "_" + k: a for k, a in arrays.items()})
    doc["passed"] = all(doc[name]["passed"] for name in held.data.REPOS)
    return doc, raw


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    score.source.store_results(*report(), DEST, KEYS)

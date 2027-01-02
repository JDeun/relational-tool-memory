"""R5729/30. Train time-matched batches for separate direct CI controls."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_ci_direct as direct
import rtm_carry_online_budget_confirmation_source_ci_train as train

source, check = train.source, train.check
REG = train.REG
TRAIN = "485a600cecd897d4c61a0a88789045431a414e38"
LOCK = "e8175785cd2e9943820188862d34d40565639a86e2f47dfa048aa6228e042370"
DEST = check.ROOT / "rtm-autoresearch-5730-confirmation-source-ci_fit.json"
RAW = DEST.with_suffix(".npz")
KEYS = (
    "run",
    "registration",
    "training",
    "source",
    "arms",
    "seeds",
    "steps",
    "batchSeeds",
)


def report():
    source.prev.verify(train.DEST, LOCK)
    with np.load(train.RAW) as f:
        x, y = f["x"], f["y"]
    full = direct.fit(x, y)
    if RAW.exists():
        with np.load(RAW) as orig:
            # Timing is descriptive. All fitted parameters, batches, and loss
            # histories are compared by the common storage verifier.
            full["seconds"] = orig["seconds"]
    doc = {
        "run": 5730,
        "registration": REG,
        "training": TRAIN,
        "source": LOCK,
        "arms": direct.ARMS,
        "seeds": direct.SEEDS,
        "steps": direct.STEPS,
        "batchSeeds": direct.BATCH_SEEDS,
        "seconds": full["seconds"].tolist(),
        "trainingRows": len(x),
        "axes": {
            "order": "seed step replacement index",
            "history": "seed linear/mlp step loss and preclip norm",
            "seconds": "seed linear/mlp wall time",
            "parameters": "linear and tanh parameter count",
            "weights": "first axis seed",
        },
    }
    return doc, full


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    source.store_results(*report(), DEST, KEYS)

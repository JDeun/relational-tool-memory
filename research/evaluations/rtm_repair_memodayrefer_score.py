"""R8631. Does the magnitude of opposed edits help decide which cases to verify?"""

import numpy as np
import rtm_repair_memodayrefer_data as data
from rtm_repair_memodayrefer_grade import SEED, grade
from rtm_repair_memodayteach_text import bank


def bound(mask, pred, target):
    # Swapping k decisions can affect up to 2k x 32 order outcomes.
    changed = mask[:, :, 0] ^ mask[:, :, 1]
    replacements = (mask[:, :, 0] & ~mask[:, :, 1]).sum(-1)
    bound = changed.mean((1, 2))
    affected = pred[:, :, 0] != pred[:, :, 1]
    if (affected & ~changed[..., None]).any():
        raise ValueError("Changed a decision outside the switched rereads")
    first = pred[:, :, 0] == target
    other = pred[:, :, 1] == target
    return {
        "replaced": replacements,
        "upper": bound,
        "affected": affected.sum((2, 3)),
        "fixed": (first & ~other).sum((2, 3)),
        "broken": (~first & other).sum((2, 3)),
    }


def report():
    frozen = data.read(8630)
    index = np.random.default_rng(data.prior.SHUFFLE).permutation(256)
    np.testing.assert_array_equal(
        data.prior.read(8623)["prompts"], np.asarray(bank())[index]
    )
    pred = frozen["prediction"]
    out = grade(pred, data.prior.read(8624)["test"], index)
    out.update(bound(frozen["mask"], pred, out["target"]))
    out["ranking"] = out["passed"][:, :, 0].all(1)
    out["signDisagreements"] = np.array(
        [
            ((x["student"] >= 0) != (x["margin"] >= 0)).sum(-1)
            for x in (data.prior.read(8625), data.prior.read(8626))
        ]
    )
    return {
        "run": 8631,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8623, 8624, 8625, 8626, 8630)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": "Compare 0 versus 1 to 7. The bound is the fraction of first-view mask disagreements, an upper limit on absolute overall accuracy movement. Counterfactual replay only.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8631, "score"), *report())

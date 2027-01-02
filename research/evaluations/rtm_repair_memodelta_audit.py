"""Post-score diagnosis of exact collisions in R7486. Does not rescore decisions."""

import numpy as np
import rtm_repair_memodelta_policy as p
from rtm_repair_apimemo_relation import features


def audit(d, r, choices):
    # Reencode each option, without consulting the correct operator or the model.
    pairs = np.stack([[features(x, y) for y in (a, b)] for x, a, b in d["runs"][:, 2]])
    if not np.array_equal(d["testPhi"][:, 2], pairs):
        raise ValueError("Unexpected query geometry")
    same = (pairs[:, 0] == pairs[:, 1]).all(1)
    selected = np.broadcast_to(
        same[:, None, None, None, None, None], choices.shape[:-1]
    )
    # Only rows on which the user actually requested the function.
    function = np.broadcast_to(np.eye(2, dtype=bool)[:, :, None, None], selected.shape)
    tied = choices[..., 2] == 0
    different = choices[..., 2] != choices[..., 0]
    if not np.array_equal(selected, tied) or (different & ~selected).any():
        raise ValueError("Diagnosis does not cover all ties and changes")
    # Zero prewrite activation per display implies an exact zero adapter edit.
    logits = r["logits"].astype(float)
    if np.count_nonzero(logits[4].reshape(2, 32, -1)[:, same]):
        raise ValueError("A collision had nonzero score")
    movement = abs(logits[2] - logits[0])
    err = r["replayError"]
    if not (
        movement.reshape(2, 32, 32, 2)[:, same] <= err.reshape(1, 32, 32, 1)[:, same]
    ).all():
        raise ValueError("More than the unedited replay error")
    observed = p.gap(
        (logits[2] - logits[0]).reshape(2, 32, 2, 2, 2, 2, 2, 2)
    ).transpose(1, 2, 3, 4, 5, 0)
    if not np.array_equal(p.choose(observed), choices[..., 0]):
        raise ValueError("Unexpected movement")
    return {
        "items": np.flatnonzero(same).tolist(),
        "unambiguous": int((function & ~tied).sum()),
        "different": int((different & function).sum()),
        "maxAbsoluteGap": float(abs(observed[function & tied]).max(initial=0)),
    }


def report():
    s = p.src
    d = p.io.load(s.DEST, p.PINS[7475])
    z = p.io.load(p.DEST, p.PINS[7485])
    return {
        m: audit(d, p.io.load(s.file(7476 + i, m), p.PINS[7476 + i]), z["paths"][i])
        for i, m in enumerate(s.MODELS)
    }


if __name__ == "__main__":
    print(report())

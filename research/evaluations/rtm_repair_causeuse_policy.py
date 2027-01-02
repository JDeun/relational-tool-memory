"""R7162. Infer trust from separate controls before updating target receipts."""

import numpy as np
import rtm_repair_blindpair_policy as panel
import rtm_repair_causecal_policy as cal
import rtm_repair_orientuse_policy as orientation
from rtm_repair_deferkeep_policy import READERS

io, PINS, REG, H = cal.io, cal.PINS, cal.REG, cal.SIGNS
POLICIES = ("none", "one", "independent", "half", "copy", "blind", "trusted")
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-causeuse-{label}.json"


DEST = file(7162, "policy")


def prior(q):
    return np.stack((7 * q, q, 1 - q, 1 - q), -1)


def posterior(q, v, r, s, c):
    """Beliefs in the four possible archive orientations given two signs."""
    errors = H[:, v] != r[..., None]
    again = H[:, 1 - v] != s[..., None]
    first = np.where(errors, 0.2, 0.8)
    second = np.where(again, 0.2, 0.8)
    likelihood = first * ((1 - c) * second + c * (errors == again))
    mass = prior(q) * likelihood
    total = mass.sum(-1, keepdims=True)
    if (total == 0).any():
        # At c=1 only worlds whose errors agree survive. These share
        # q or (1-q), which cancels in the continuous endpoint limit.
        mass = np.where(total == 0, np.array([7, 1, 1, 1]) * likelihood, mass)
        total = mass.sum(-1, keepdims=True)
    return mass / total


def states(q, matches, estimate):
    if (
        q.shape != (4, 16)
        or estimate.shape != (2, 17)
        or matches.shape != (4, 2, 2, 16)
    ):
        raise ValueError("Expected observed signs and two calibration maps")
    if not np.isin(matches, (-1, 1)).all() or not all(
        ((x >= 0) & (x <= 1)).all() for x in (q, estimate)
    ):
        raise ValueError("Invalid probabilities or outcomes")
    setting = np.column_stack((np.tile([0.0, 0.5, 1.0], (17, 1)), estimate.T))[
        :, :, None, None
    ]
    out = np.empty((17, 4, 2, 2, 2, 7, 16), np.int8)
    out[..., 0, :] = np.arange(4)[None, :, None, None, None, None]
    for w, v, b in np.ndindex(4, 2, 2):
        r = matches[w, v, b]
        single = prior(q[w]) * np.where(H[:, v] == r[:, None], 0.8, 0.2)
        single = single / single.sum(-1, keepdims=True)
        for t in (0, 1):
            s = matches[w, 1 - v, t]
            joint = posterior(q[w], v, r, s, setting)
            beliefs = np.concatenate(
                (np.broadcast_to(single, (17, 1, 16, 4)), joint), 1
            )
            edit = np.where(beliefs @ (H == 1) >= 0.5 - EPS, 1, -1)
            updated = edit * H[w]
            code = (updated[..., None, :] == H).all(-1)
            if not (code.sum(-1) == 1).all():
                raise ValueError("Unobserved edit")
            out[:, w, v, b, t, 1:] = code.argmax(-1)
    return out


def build(data, fixed, alpha, estimate):
    from rtm_repair_blindpair_tools import execute

    replies, matches = cal.responses(data, execute)
    q = orientation.infer(
        data["historyExample"], data["gram"], fixed["labels"][:4], alpha
    )
    state = states(q, matches, estimate)
    original = orientation.readers(fixed, True)[:, :4]
    added = np.stack([fixed["residual"][:, :4], fixed["late"][:, :4]], axis=2)
    bank = np.concatenate((original, added), axis=2)
    return {
        "replies": replies,
        "matches": matches,
        "q": q,
        "state": state,
        "bank": bank,
    }


def report():
    d = io.load(panel.src.DEST, PINS[7153])
    f = io.load(panel.DEST, PINS[7156])
    estimate = io.load(cal.DEST, PINS[7159])["estimate"]
    alpha = io.load(orientation.fit.DEST, PINS[7126])["alpha"]
    return {
        "run": 7162,
        "registration": REG,
        "sources": [PINS[n] for n in (7126, 7153, 7156, 7159)],
        "policies": POLICIES,
        "readers": READERS,
        "layout": "State by calibration mismatch count, original orientation, first input, first and second error, policy and target slot. Bank by model, updated state, reader and request. No target label used for selection.",
    }, build(d, f, alpha, estimate)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6723. Rebuild through an erroneous transcription, then restore the original."""

import numpy as np
import rtm_repair_switchboard_policy as policy

src = policy.src
PINS, io = src.PINS, src.io
DEST = src.file(6723, "revise")
TIME = 36


def replay(seen, flip, reply):
    if (
        flip.shape != reply.shape
        or flip.shape[1:] != seen.shape[:-1]
        or not np.isin(reply, [0, 1]).all()
        or not np.isin(flip, [-1, 0, 1, 2, 3]).all()
    ):
        raise ValueError("Unexpected receipts")
    p = np.broadcast_to(policy.prior(policy.PERMS), (*flip.shape[:-1], 25))
    states = []
    codes = []
    for t in range(flip.shape[-1]):
        x = seen[..., t, :]
        states.append(p)
        codes.append(policy.predict_joint(x, p, policy.PERMS))
        obs = x ^ (flip[..., t, None] == np.arange(4))
        p = policy.update_joint(p, obs, reply[..., t], t, policy.PERMS)
    return np.stack(states, -2), np.stack(codes, -2)


def report():
    w = io.load(src.DEST, PINS[6721])
    u = io.load(policy.DEST, PINS[6722])
    flip = u["flip"][2]
    copied = u["reply"][2].copy()
    copied[..., TIME] ^= 1
    wrong, bad = replay(w["seen"], flip, copied)
    # Recover the paid bit from the immutable original library output.
    raw = u["raw"][2, ..., TIME]
    f = np.arange(6)[:, None]
    pair = w["book"][f, w["variant"][..., TIME], 2 + TIME % 2]
    if not ((raw[..., None] == pair).sum(-1) == 1).all():
        raise ValueError("Unknown source receipt")
    copied[..., TIME] = raw == pair[..., 1]
    restored, fixed = replay(w["seen"], flip, copied)
    np.testing.assert_array_equal(copied, u["reply"][2])
    np.testing.assert_array_equal(restored, u["state"][2])
    np.testing.assert_array_equal(fixed, u["codes"][2, 3])
    np.testing.assert_array_equal(
        wrong[..., : TIME + 1, :], restored[..., : TIME + 1, :]
    )
    return {
        "run": 6723,
        "registration": src.REG,
        "sources": [PINS[k] for k in (6721, 6722)],
        "altered": TIME,
        "layout": "Keep all purchased inputs, flips and later replies fixed. Correct a single bit from its stored raw response. Pre-purchase maximum posterior error and decisions by scenario, family, path, time, service.",
    }, {
        "bad": bad,
        "fixed": fixed,
        "wrongMax": abs(wrong - restored).max(-1),
        "fixedMax": abs(restored - u["state"][2]).max(-1),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

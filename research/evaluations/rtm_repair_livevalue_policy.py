"""R7240. Specify all expected live actions using only the precommitted paths."""

import numpy as np
import rtm_repair_livevalue_data as src
import rtm_repair_writevalue_policy as p

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(7240, "policy")


def expected(data, policy, trial):
    i = 2 * data["index"][:, 0] + data["index"][:, 1]
    paths = src.scenarios()
    state = trial["stopState"][..., 1, :]
    labels, _ = p.dev.gain.relation(data)
    signs, C = src.histories(labels, state, policy["confidence"])
    if not all(
        np.array_equal(data[k], x)
        for k, x in (
            ("signs", signs),
            ("confidence", C),
            ("benefit", policy["beta"][:, 0]),
        )
    ):
        raise ValueError("Different live inputs")
    s = np.zeros((6, 128), np.int8)
    s[1, i // 2 == 2] = 1
    s[3:] = state[paths][:, i]
    # Simultaneously flipping the two signs negates d and a. Neither the
    # absolute magnitudes nor their product changes, so the action is fixed.
    mode = np.repeat(policy["clean"][0, :, None], 6, axis=1)
    idx = tuple(u[:, i] for u in paths[:-1]) + (np.arange(128),)
    for m in range(2):
        mode[m, 3:] = policy["mode"][0, m][idx]
    return {"state": s, "mode": mode}


def report():
    trial = io.load(p.g.DEST, PINS[7231])
    policy = io.load(p.DEST, PINS[7234])
    data = io.load(src.DEST, PINS[7237])
    return {
        "run": 7240,
        "registration": REG,
        "sources": [PINS[n] for n in (7231, 7234, 7237)],
        "layout": "Expected final signs by ticket and decision by model. Computed without live readouts. Group-two reversal at confidence one leaves the sign-symmetric router invariant.",
    }, expected(data, policy, trial)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R8331. Independently bound every mixed strategy by the two-world dual."""

import numpy as np
import rtm_repair_memotimemix_policy as p
from rtm_repair_memotimehedge_verify import validate
from rtm_repair_memotimemix_check import check
from rtm_repair_memotimemix_dual import dual

io, PINS = p.io, p.PINS
DEST = p.file(8331, "verify")


def objective(reward, arm, prob, value):
    if not (np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()):
        raise ValueError("Invalid mixture")
    if ((arm < 0) | (arm >= 28)).any() or (arm[..., 0] > arm[..., 1]).any():
        raise ValueError("Invalid pair")
    pure = arm[..., 0] == arm[..., 1]
    np.testing.assert_array_equal(prob[pure], 1)
    bound = np.stack([dual(r) for r in reward])
    outcomes = np.take_along_axis(reward, arm[:, :, None, :], axis=-1)
    low = (
        prob[..., None] * outcomes[..., 0] + (1 - prob[..., None]) * outcomes[..., 1]
    ).min(-1)
    np.testing.assert_allclose(value, low, atol=1e-12, rtol=0)
    err = np.abs(bound - low).max()
    if err > 1e-10:
        raise ValueError("Primal and dual objectives differ")
    return err


def report():
    base = io.load(p.p.p.file(8276, "score"), PINS[8276])
    r = io.load(p.p.DEST, PINS[8326])
    earlier = io.load(p.p.file(8327, "score"), PINS[8327])
    h = io.load(p.DEST, PINS[8329])
    z = io.load(p.file(8330, "score"), PINS[8330])
    rows = []
    for j, name in enumerate(p.p.p.MODELS):
        state = io.load(p.p.p.file(8273 + j, name), PINS[8273 + j])["states"]
        arm = h["arms"][j]
        probability = h["weight"][j]
        value = h["value"][j]
        err = objective(r["reward"][j], arm, probability, value)
        np.testing.assert_array_equal(np.sort(h["pick"][j], axis=-1), p.p.PAIRS[arm])
        branch = validate(h, base, j, state, z)
        np.testing.assert_array_equal(branch, z["branch"][j])
        gain = (value - r["guarantee"][j, :, :, 0]).mean()
        np.testing.assert_allclose(gain, z["gain"][j], atol=1e-12, rtol=0)
        np.testing.assert_array_equal((arm[..., 0] != arm[..., 1]).sum(), z["mixed"][j])
        weighted = (branch * np.stack((probability, 1 - probability), axis=-1)).sum(-1)
        complete = np.concatenate([weighted[..., None], earlier["success"][j]], axis=2)
        y = check(complete, base["group"], {k: a[j] for k, a in z.items()})
        rows.append(
            {**y, "dualError": err, "modelGain": gain, "modelPassed": gain >= 0.001}
        )
    return {
        "run": 8331,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8273, 8274, 8276, 8326, 8327, 8329, 8330)],
        "layout": "Independent worst-case bound and mixture expectation. Numerical improvement and held behavior scored separately.",
    }, p.p.stack(rows)


if __name__ == "__main__":
    io.save(DEST, *report())

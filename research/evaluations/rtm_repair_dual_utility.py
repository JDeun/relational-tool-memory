"""R6361. Value of choosing which of two possible checks to perform."""

import numpy as np
import rtm_repair_dual_select as select

io = select.io
data = select.data
PINS = select.PINS
policy = select.policy
LOCK = "05379fa84fa25515600ce3c282cf047bf354528f"
DEST = data.file(6361, "utility")
MODES = ("record", "highest", "uniform", "adaptive")


def evaluate(a, p, z, s, law, i):
    sizes = z["sizes"]
    seen, weight, episode = select.posterior(law, z["error"][i])
    ordinary = z["base"][i]
    corrected = np.moveaxis(p["choice"], -1, -3)
    base = verified = 0.0
    for bit in (0, 1):
        h = np.arange(64) ^ bit
        w = weight[bit, :, None, None]
        base = base + w * select.reward(
            ordinary, 1.0 - s["topic"], episode[h], a["cases"]
        )
        verified = verified + w * select.reward(
            corrected[..., h, :, :], 1.0 - s["topic"], episode[h], a["cases"]
        )
    current = base.mean((-1, -2))[..., None]
    history = verified.mean((-1, -2))[..., None]
    prob = select.maximum(z["risk"][i], sizes)
    np.testing.assert_allclose(prob.sum(-1), 1.0, atol=1e-12, rtol=0)
    risk = (1 - base).reshape(*base.shape[:-2], 1, -1)
    top = current + (prob * risk).sum(-1) / sizes
    uniform = current + (1 - current) / sizes
    decision = z["audit"][i]
    adaptive = np.where(decision, history, top)
    conditional = np.stack(np.broadcast_arrays(history, top, uniform, adaptive))
    value = (conditional * seen[:, None]).sum(-2)
    record = (decision * seen[:, None]).sum(-2)
    np.testing.assert_allclose(
        value[0],
        np.broadcast_to(s["mean"][..., None], top.shape[:-2] + (len(sizes),)),
        rtol=0,
        atol=1e-12,
    )
    return conditional, value, record


def report():
    a = io.load(data.DEST, PINS[6347])
    p = io.load(policy.DEST, PINS[6352])
    s = io.load(select.trust.verify.score.DEST, PINS[6354])
    law = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    z = io.load(select.DEST, PINS[6360])
    rows = [evaluate(a, p, z, s, law, i) for i in range(len(z["error"]))]
    conditional, value, record = [np.stack(x) for x in zip(*rows, strict=True)]
    best = value[:, :2].max(1)
    delta = value[:, 3] - best
    average = value[:, 3].mean((0, -1))
    gap = average[:, :, 0] - average[:, :, policy.EXTERNAL].max(-1)
    checks = np.stack(
        [delta.mean((0, -1)) >= 0.0005 - 1e-12, delta.min((0, -1)) >= -0.002 - 1e-12],
        -1,
    )
    return {
        "run": 6361,
        "registration": select.REG,
        "freeze": LOCK,
        "sources": [PINS[k] for k in (6311, 6347, 6352, 6354, 6360)],
        "modes": MODES,
        "arms": policy.ARMS,
        "layout": "Values by error rate, allocation, model, seed, first policy and group size. Conditional inserts the observed history before size. Delta subtracts the stronger fixed policy in each cell. The upper current check is allocated before first returns.",
    }, {
        "conditional": conditional,
        "value": value,
        "record": record,
        "delta": delta,
        "average": average,
        "gap": gap,
        "checks": checks,
    }


if __name__ == "__main__":
    io.save(DEST, *report())

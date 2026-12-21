"""R6652. Rebuild both residual controls from chronological evidence in NumPy."""

import json

import numpy as np
import rtm_repair_guard_score as score

data = score.data
PINS = data.PINS
io = data.io
policy = score.policy
REG = "c0ea93b537882578a45ce67f7acc7ac6c7da41dd"
DEST = data.file(6652, "residual")


def design(f, p, b):
    # Time-order records and signed focus, without the model-side fusion code.
    first = (f[..., 0, :6] * p.mean(-2)[..., 0, None]).astype(np.float32)
    second = (f[..., 1, :6] * p.mean(-2)[..., 1, None]).astype(np.float32)
    conflict = p.sum(-1).prod(-1) < 0
    product = np.where(conflict[..., None], 0, first + second)
    diff = ((p[..., 0, :] - p[..., 1, :]) * 0.5).astype(np.float32).sum(-1)
    x = np.concatenate([product, diff[..., None], b[..., None].astype(np.float32)], -1)
    return np.concatenate(
        [x, x * f[..., 0, 6, None].clip(-1, 1).astype(np.float32)], -1
    )


def reconstruct(x, u, s, base):
    def layer(x, k):
        return x @ u[k + "weight"][s].T + u[k + "bias"][s]

    linear = layer(x, "ext0_")
    tanh = layer(np.tanh(layer(x, "ext1_0.")), "ext1_2.")
    return np.stack([linear[..., 0], tanh[..., 0]]) + base


def report():
    trace = io.load(policy.prior.replica.trust.DEST, PINS[6591])
    v = io.load(
        policy.prior.replica.stream.mass.previous.score.channel.DEST, PINS[6412]
    )
    take = list(policy.prior.CONDITIONS)
    tickets = trace["ticket"][take, ..., ::97].ravel()
    obs = trace["observed"][take, ..., ::97, :].reshape(-1, 2)
    errors = np.empty((2, 2, 2, 2))
    restore = np.empty((2, 2, 2, 2), int)
    live = np.empty((2, 2, 2, 4))
    for j, name in enumerate(data.MODELS):
        path = data.file(6645 + j, "apply-" + name)
        u = io.load(path, PINS[6645 + j])
        meta = json.loads(path.read_text())
        w = trace["weight"][j, take, ..., ::97, :].reshape(-1, 2)
        p = v["part"][obs] * w[..., None]
        for r, role in enumerate(policy.prior.ROLES):
            b = u[role + "_base"][tickets]
            x = design(u[role + "_features"][tickets], p, b)
            if x.shape != (1024, 16):
                raise ValueError("Missing evidence")
            for s in range(2):
                expected = u[role + "_external"][s, ..., ::97].reshape(2, -1)
                alt = reconstruct(x, u, s, b)
                errors[j, r, s] = abs(expected - alt).max(-1)
                np.testing.assert_allclose(alt, expected, atol=1.0e-4, rtol=0)
                rec = u[role + "_repair"][s]
                if not (rec > 0).all():
                    raise ArithmeticError("Ineffective correction")
                restore[j, r, s] = rec[..., 2:].sum((0, 1))
                item = meta["details"][role][s]
                live[j, r, s] = [*item["live"], item["gap"], item["ratio"]]
    if (
        not (live[..., 0] == 24).all()
        or live[..., 1:3].max() > 1.0e-3
        or live[..., 3].max() > 0.10001
    ):
        raise ValueError("Replay discrepancy")
    return {
        "run": 6652,
        "registration": REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6412, 6591, 6645, 6646)],
        "step": 97,
        "samplesPerRoleAndSeed": len(tickets),
        "layout": "Maximum residual discrepancy by model, role, seed and direct reader. Count changed states and outputs restored exactly. Full-model check count, max live error, unchanged replay error, relative norm.",
    }, {"error": errors, "restore": restore, "live": live}


if __name__ == "__main__":
    io.save(DEST, *report())

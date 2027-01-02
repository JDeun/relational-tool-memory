"""R6391. Separate ticket reading from direction inference before revealing the key."""

import numpy as np
import rtm_repair_transfer_policy as policy

channel = policy.channel
io = channel.io
PINS = channel.PINS
REG = "2b5f87059594e309cc78c4664e1a42cd63746942"
DEST = channel.file(6391, "separate")
GRID = np.array([100.0, 10.0, 1.0, 0.1, 0.01])
NAMES = ("ridge", "pureEpisode", "pureRelation")


def fit(x, y, scale):
    penalty = np.eye(x.shape[1])
    penalty[0, 0] = 0
    return np.linalg.solve(x.T @ x + scale * penalty, x.T @ y)


def ridge(a, u, v):
    # Use the existing model-specific training-only feature scaling throughout.
    def design(features):
        x = (features / u["scale"]).clip(-3, 3)
        return np.column_stack([np.ones(len(x)), x.reshape(len(x), 12)])

    x = design(u["devFeatures"])
    y = 1 - 2 * a["train"].astype(float)
    group = a["dev_family"]
    if len(y) != 96 or len(np.unique(group)) != 12:
        raise ValueError("Development grouping")
    errors = []
    for scale in GRID:
        pred = np.zeros(len(y))
        for f in np.unique(group):
            test = group == f
            pred[test] = x[test] @ fit(x[~test], y[~test], scale)
        errors.append((pred - y) ** 2)
    error = np.stack(errors)
    scale = GRID[error.mean(1).argmin()]
    coef = fit(x, y, scale)
    return error, coef, design(v["features"]) @ coef


def pure_indices(parts):
    result = []
    for k in (0, 1):
        valid = (parts[:, 1 - k] == 0) & (parts[:, k] > 0)
        if not valid.any():
            raise ValueError("Missing pure channel")
        result.append(np.where(valid, parts[:, k], -1).argmax())
    return np.asarray(result)


def report():
    a = io.load(policy.prior.data.DEST, PINS[6364])
    v = io.load(channel.DEST, PINS[6383])
    p = io.load(policy.DEST, PINS[6387])
    indices = pure_indices(v["part"])
    fitted = []
    for j, name in enumerate(policy.MODELS):
        u = io.load(policy.prior.file(6369 + j, "apply-" + name), PINS[6369 + j])
        fresh = io.load(channel.file(6385 + j, name), PINS[6385 + j])
        fitted.append(ridge(a, u, fresh))
    error, coef, topic = map(np.stack, zip(*fitted, strict=True))
    trained = np.broadcast_to(topic[:, None, None, :], (2, 2, 1, 48))
    pure = np.take(p["score"][:, :, 0], indices, axis=-1).swapaxes(-1, -2)
    reader = np.concatenate([trained, pure], axis=2)
    direction = np.sign(
        v["fraction"][:, 0] * v["fraction"][:, 3]
        + v["fraction"][:, 1] * v["fraction"][:, 2]
    )
    choices = np.sign(reader)[..., None] * direction
    if not np.isfinite(choices).all():
        raise ArithmeticError("Undefined choices")
    return {
        "run": 6391,
        "registration": REG,
        "readers": NAMES,
        "sources": [PINS[k] for k in (6364, 6369, 6370, 6383, 6385, 6386, 6387)],
        "layout": "Development fold squared errors by penalty and ticket, fitted ridge coefficients, fixed pure channel indices. Text scores by model, seed, reader, ticket. Signed choice adds the unique write index.",
    }, {
        "grid": GRID,
        "error": error,
        "coef": coef,
        "index": indices,
        "text": reader,
        "choice": choices.astype(np.int8),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

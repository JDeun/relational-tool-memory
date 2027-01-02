"""R7011. Check regularized optima, role probabilities and setting decisions."""

import numpy as np
import rtm_repair_commonflip_verify as flip
import rtm_repair_roletrust_policy as src

panel, glass = flip.panel, flip.glass
read = glass.paired.read
io, PINS = src.io, src.PINS
DEST = src.file(7011, "verify")
COLUMNS = ((0, 3), (0,), (1, 3), (2, 3), (1,), (2,), (3,))


def features(raw, routes):
    """Paired margins in ticket, order, d, u, z order and single-display text."""
    values = []
    for name, n in (("shared", 1024), ("blank", 128), ("route", 128)):
        logits = read(raw, name + "Logits", (n, 2))
        margin = (logits[:, 0] - logits[:, 1]).reshape(64, 2, -1)
        if n == 1024:
            margin = margin.reshape(64, 2, 2, 2, 2)
            delta = margin - margin[:, ::-1, ::-1, ::-1]
        else:
            delta = margin - margin[:, ::-1]
        values.append(np.repeat(delta.ravel(), 1024 // n))
    values.append(np.repeat(glass.lexical(routes.ravel()), 8))
    return np.column_stack(values)


def stationary(x, side, coef):
    """The positive ridge term makes the standardized objective strictly convex."""
    y = np.repeat(np.where(side[:, None] == np.arange(2), 1, -1), 8)
    rms = np.linalg.norm(x, axis=0) / np.sqrt(len(x))
    if not np.isfinite(rms).all() or not (rms > 0).all():
        raise ValueError("Missing role feature")
    errors = []
    for w, cols in zip(coef, COLUMNS, strict=True):
        active = np.isin(np.arange(4), cols)
        if (w[~active] != 0).any():
            raise ValueError("Unused role feature has a nonzero coefficient")
        residual = (np.tanh((x @ w) / 2) - y) / 2
        gradient = (x / rms).T @ residual / len(x) + 0.01 * w * rms
        errors.append(abs(gradient[active]).max())
    if not np.isfinite(errors).all() or max(errors) > 1e-12:
        raise ValueError("Incorrect regularized logistic optimum")
    return np.array(errors)


def decode(raw, routes, grid, coef):
    """Use the R7005 sign reconstruction and retest every role intervention."""
    order, strong, pos, ticket, z = np.indices(glass.paired.PANEL)
    display = np.where(order == strong, pos, 1 - pos)
    d = 2 * display - 1
    x = features(raw, routes)
    fitted = np.tanh(x @ coef.T / 2).reshape(64, 2, 2, 2, 2, 7)
    direct = np.tanh(x[:, 1:3] / 4).reshape(64, 2, 2, 2, 2, 2)
    roles = np.zeros((21, len(grid), *d.shape))
    # Only the shared, blank and short displays are needed by these 21 readers.
    hard = glass.paired.vote(x).reshape(64, 2, 2, 2, 2, 4)
    plane = panel.contrast(raw)
    evidence = np.stack([np.sign(plane), np.sign(plane @ raw["transfer"])], -2)
    signs = np.empty((2, len(grid), *d.shape, 2), np.int8)
    for g, h in enumerate(grid):
        idx = (ticket, order, display, pos, 1 - z if h < 0 else z)
        roles[:5, g] = np.moveaxis(hard[idx], -1, 0)[[0, 0, 1, 2, 3]]
        signs[:, g] = np.moveaxis(evidence[idx], -2, 0)
        if h < 0:
            signs[:, g, ..., 1] *= -1
        roles[5:7, g] = np.moveaxis(direct[idx], -1, 0)
        roles[7:14, g] = np.moveaxis(fitted[idx], -1, 0)
    zero = list(grid).index(0)
    roles[14:16] = roles[7]
    roles[[17, 19, 20]] = glass.paired.vote(roles[[7, 9, 10]])
    roles[18] = roles[7, zero]
    u = 2 * pos - 1
    exact = np.stack([u, u * (2 * z - 1)], -1).astype(np.int8)
    bits = np.broadcast_to(exact, (*roles.shape, 2)).copy()
    bits[[0, 15]] = signs[0]
    bits[[1, 7, 8, 17]] = signs[1]
    bits[18] = signs[1, zero]
    choice = glass.paired.decide(grid[:, None, None, None, None, None], d, roles, bits)
    choice[16] = u
    if "splitPlane" in raw and not np.array_equal(
        choice[:7], panel.decode(raw, grid, routes)[0][flip.METHODS]
    ):
        raise ValueError("R7006 controls changed")
    return choice, roles


def physical(raw, routes, coef):
    """Use actual intervention measurements to recompute method 7 at h=.9."""
    d, u, z = np.unravel_index(np.arange(64) % 8, (2, 2, 2))
    first = 2 * np.column_stack([d, u, z]) - 1
    pair = np.stack([first, first * [-1, -1, 1]], axis=1).reshape(128, 3)
    if not np.array_equal(raw["physicalState"], [pair, pair * [1, 1, -1], pair]):
        raise ValueError("Invalid physical intervention")
    logits = read(raw, "physicalLogits", (3, 128, 2))
    plane = read(raw, "physicalPlane", (3, 128, 2))
    margin = logits[..., 0] - logits[..., 1]
    delta = margin[:, ::2] - margin[:, 1::2]
    role = np.tanh((coef[0, 0] * delta + coef[0, 3] * glass.lexical(routes[:, 0])) / 2)
    bits = np.sign(((plane[:, ::2] - plane[:, 1::2]) / 2) @ raw["transfer"])
    choice = glass.paired.decide(0.9, first[:, 0], role, bits)
    picked = glass.paired.vote(role)
    ordinary = read(raw, "ordinaryFirst", (6,)) != read(raw, "ordinaryLast", (6,))
    checks = np.array(
        [
            abs(logits[2] - logits[0]).max(),
            abs(plane[2] - plane[0]).max(),
            abs(read(raw, "ordinaryError", (6,))).max(),
            ordinary.sum(),
            np.count_nonzero(picked[2] - picked[0]),
            np.count_nonzero(choice[2] - choice[0]),
            np.count_nonzero(picked[1] - picked[0]),
            np.count_nonzero(choice[1] - choice[0]),
        ]
    )
    return choice, picked, checks


def brier(roles, side, joint):
    """Compute the role loss in display coordinates before averaging paths."""
    loss = np.zeros((*roles.shape[:3], 64))
    for order, strong, pos in np.ndindex(2, 2, 2):
        truth = np.where(side == order, 1, -1)
        prediction = roles[:, :, :, order, strong, pos]
        sq = ((prediction - truth[:, None]) / 2) ** 2
        loss += (2 * sq[..., 0] + 5 * sq[..., 1]) / 56
    return np.einsum("crg,mbgt->crmbt", joint.sum(2), loss)


def verify(
    old,
    training,
    data,
    count,
    captures,
    policy,
    score,
    *,
    EN=panel.EN,
    KO=panel.KO,
    tools=panel.tools,
):
    train_side = glass.requested(old)
    side = glass.requested(data, EN, KO, tools)
    signs = glass.path_signs(data, tools)
    latent = glass.archive.latent(count, signs, glass.archive.activation(count))
    reference, joint, _ = flip.reference()
    grid = reference["grid"]
    if not np.array_equal(grid, policy["grid"]):
        raise ValueError("Changed reversal grid")
    coef = read(policy, "coef", (2, 7, 4))
    weights = read(data, "weights", (2, 2, 2))
    grad, predictions, replays = [], [], []
    for past, raw, slopes, w in zip(training, captures, coef, weights, strict=True):
        grad.append(stationary(features(past, old["route"]), train_side, slopes))
        current = {**raw, "transfer": w}
        predictions.append(decode(current, data["route"], grid, slopes))
        replays.append(physical(current, data["route"], slopes))
    choice, role = [np.stack(x) for x in zip(*predictions, strict=True)]
    actual, picked, checks = [np.stack(x) for x in zip(*replays, strict=True)]
    restored = (checks[:, :3] <= 0.002).all(1) & (checks[:, 3:6] == 0).all(1)
    for field, value in (
        ("choice", choice),
        ("physicalChoice", actual),
        ("physicalRole", picked),
    ):
        if not np.array_equal(policy[field], value):
            raise ValueError(f"Incorrect {field}")
    if "passed" in policy and not np.array_equal(policy["passed"], restored):
        raise ValueError("Incorrect restoration flags")
    targets = {
        "rate": glass.live.expected(choice, latent, side, joint),
        "brier": brier(role, side, joint),
    }
    errors = {
        "gradient": np.stack(grad),
        "checksError": abs(read(policy, "checks", checks.shape) - checks),
        "roleError": abs(read(policy, "role", role.shape) - role)
        .reshape(2, 21, -1)
        .max(-1),
    }
    for field, want in targets.items():
        errors[field + "Error"] = abs(read(score, field, want.shape) - want).max(-1)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Incorrect role, choice rate or probability loss")
    return {
        **errors,
        "restored": restored,
        "maxError": np.asarray(worst),
        "checked": np.asarray(targets["rate"].size),
        "decisions": np.asarray(choice.size),
        "passed": np.asarray(True),
    }


def report():
    old = io.load(glass.src.DEST, PINS[6988])
    training = [
        io.load(glass.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 6989)
    ]
    data = io.load(panel.src.DEST, PINS[7000])
    panel.disjoint(old, data)
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    captures = [
        io.load(panel.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 7001)
    ]
    policy = io.load(src.DEST, PINS[7009])
    score = io.load(src.file(7010, "score"), PINS[7010])
    return {
        "run": 7011,
        "registration": src.REG,
        "sources": [
            PINS[n] for n in (6926, 6988, 6989, 6990, 7000, 7001, 7002, 7009, 7010)
        ],
        "layout": "Check the standardized logistic gradients on R6988, frozen selectors, role losses by ticket, physical replay at h=0.9, and all setting accuracies. Restored is separate from numerical agreement.",
    }, verify(old, training, data, count, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

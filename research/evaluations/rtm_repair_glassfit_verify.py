"""R6999. Audit disjoint calibration, independent sign means and ticket outcomes."""

import numpy as np
import rtm_repair_glass_verify as glass
import rtm_repair_glassfit_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6999, "verify")
MODES = ("split", "shared", "signal")


def eligible(pair):
    """Remove every ticket sharing either candidate, regardless of display order."""
    if (
        pair.shape != (64, 2)
        or pair.dtype.kind not in "iu"
        or (pair[:, 0] == pair[:, 1]).any()
    ):
        raise ValueError("Invalid operation pairs")
    candidates = list(map(set, pair))
    mask = np.array([[a.isdisjoint(b) for b in candidates] for a in candidates])
    if not mask.any(1).all():
        raise ValueError("Missing disjoint training fold")
    return mask


def predict(raw, mask):
    """Solve the augmented system directly, avoiding normal equations."""
    index = np.indices((64, 2, 2, 2, 2))
    ticket, _, d, pos, z = index.reshape(5, 1024)
    left = 2 * d - 1
    y = (2 * pos - 1)[:, None] * np.column_stack([np.ones(1024), 2 * z - 1])
    result = np.zeros((2, 3, 1024, 2))
    weights = np.zeros((2, 3, 64, 3, 2))
    folds, which = np.unique(mask, axis=0, return_inverse=True)
    for j, name in enumerate(MODES):
        plane = glass.paired.read(raw, name + "Plane", (1024, 2)).reshape(
            64, 2, 2, 2, 2, 2
        )
        m = ((plane - plane[:, ::-1, ::-1, ::-1]) / 2).reshape(1024, 2)
        for k, x in enumerate((np.column_stack([m, left]), m)):
            width = x.shape[1]
            for i, fold in enumerate(folds):
                train = fold[ticket]
                test = which[ticket] == i
                if (train & test).any() or not train.any():
                    raise ValueError("Training leakage or empty fold")
                n = int(train.sum())
                rms = np.linalg.norm(x[train], axis=0) / np.sqrt(n)
                if not (rms > 0).all():
                    raise ValueError("Missing feature variation")
                augmented = np.vstack(
                    [x[train] / rms, np.sqrt(0.01 * n) * np.eye(width)]
                )
                labels = np.vstack([y[train], np.zeros((width, 2))])
                coef = np.linalg.lstsq(augmented, labels, rcond=None)[0]
                weights[k, j, which.ravel() == i, :width] = coef / rms[:, None]
                result[k, j, test] = (x[test] / rms) @ coef
    return weights, result


def soft(h, d, role, means):
    """Enumerate the four sign pairs, including zero-probability cases."""
    x, y = means[..., 0], means[..., 1]
    result = np.zeros_like(x, dtype=float)
    for u, v in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        mass = (1 + u * x) * (1 + v * y) / 4
        p = 0.5 + h / 2 if u != v else 0.5 - h / 5
        strong = 0.5 + 0.3 * p
        weak = 0.5 - 4 * p / 3
        result += mass * (u * (strong + weak) + d * role * (strong - weak)) / 2
    return result


def decode(raw, pred, grid, routes):
    choices, role, bits = glass.decode(raw, grid, routes)
    order, strong, pos, ticket, z = np.indices(glass.paired.PANEL)
    display = np.where(strong == order, pos, 1 - pos)
    d = 2 * display - 1
    fitted = pred.reshape(2, 3, 64, 2, 2, 2, 2, 2)
    extra = np.empty((12, len(grid), *glass.paired.PANEL), dtype=np.int8)
    estimate = np.empty((*extra.shape, 2))
    for g, h in enumerate(grid):
        reaction = 1 - z if h < 0 else z
        where = (ticket, order, display, pos, reaction)
        current = role[:3, g]
        for k in range(2):
            signal = fitted[k][(slice(None), *where)] * np.array(
                [1, -1 if h < 0 else 1]
            )
            x = signal.clip(-1, 1)
            hard = np.sign(signal)
            j = 6 * k
            estimate[j : j + 3, g] = x
            estimate[j + 3 : j + 6, g] = hard
            extra[j : j + 3, g] = glass.paired.vote(soft(h, d, current, x))
            extra[j + 3 : j + 6, g] = glass.paired.decide(h, d, current, hard)
    return np.concatenate([choices, extra]), np.concatenate([bits, estimate])


def expected(side, latent, joint, choice, estimate):
    rates = glass.live.expected(choice, latent, side, joint)
    correct = np.zeros((*choice.shape[:3], 2, 64, 2))
    squared = np.zeros_like(correct)
    for order, strong, pos in np.ndindex(2, 2, 2):
        x = estimate[:, :, :, order, strong, pos]
        truth = (2 * pos - 1) * np.array([[1, -1], [1, 1]])
        prob = latent[:, pos].sum(-1)
        correct += np.einsum("mbgtzc,pz->mbgptc", np.sign(x) == truth, prob) / 8
        squared += np.einsum("mbgtzc,pz->mbgptc", ((x - truth) / 2) ** 2, prob) / 8
    return {
        "rate": rates[:, 0],
        "bitRate": np.einsum("epg,mbgptc->embtc", joint[:, 0], correct),
        "brier": np.einsum("epg,mbgptc->embtc", joint[:, 0], squared),
    }


def verify(data, count, controls, captures, policy, score):
    side = glass.requested(data)
    mask = eligible(data["pair"])
    if not np.array_equal(policy["mask"], mask):
        raise ValueError("Incorrect eligibility mask")
    weights, pred = [
        np.stack(x) for x in zip(*(predict(raw, mask) for raw in captures), strict=True)
    ]
    # Slopes are in raw coordinates and can scale inversely with very
    # small signal amplitudes. Compare each fold relative to its largest slope.
    scale = np.maximum(1, abs(weights).max((-2, -1), keepdims=True))
    weight_error = (
        abs(glass.paired.read(policy, "weights", weights.shape) - weights) / scale
    )
    pred_error = abs(glass.paired.read(policy, "pred", pred.shape) - pred)
    if pred_error.max() > 1e-12:
        raise ValueError("Incorrect held-out predictions")
    grid, columns, all_mass = glass.control_mass(controls)
    if not np.array_equal(policy["grid"], controls["grid"]):
        raise ValueError("Changed posterior grid")
    rows = [
        decode(raw, p, grid, data["route"])
        for raw, p in zip(captures, pred, strict=True)
    ]
    choice, estimate = [np.stack(x) for x in zip(*rows, strict=True)]
    if not np.array_equal(policy["choice"], choice[:, :, columns]):
        raise ValueError("Incorrect calibrated decisions")
    latent = glass.archive.latent(
        count, glass.path_signs(data), glass.archive.activation(count)
    )
    joint = all_mass[[0, 10], :1]
    errors = {
        "predError": pred_error.max(3),
        "weightRelativeError": weight_error.max((-3, -2, -1)),
    }
    for key, target in expected(side, latent, joint, choice, estimate).items():
        observed = glass.paired.read(score, key, target.shape)
        errors[key + "Error"] = abs(observed - target).max(3)
    worst = max(x.max() for x in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Mismatched calibration, setting or sign accuracy")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(score["rate"].size),
        "decisions": np.asarray(policy["choice"].size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(glass.src.DEST, PINS[6988])
    count = io.load(glass.archive.law.DEST, PINS[6926])["count"]
    controls = io.load(glass.live.src.file(6985, "policy"), PINS[6985])
    captures = [
        io.load(glass.src.file(n, m), PINS[n])
        for n, m in enumerate(("qwen", "gemma"), 6989)
    ]
    policy = io.load(src.file(6997, "policy"), PINS[6997])
    score = io.load(src.file(6998, "score"), PINS[6998])
    return {
        "run": 6999,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6988, 6989, 6990, 6997, 6998)],
        "layout": "Disjoint candidate sets, augmented least squares, four-sign marginalization and integer control counts. Checked counts setting rates by ticket in design and common failure, each under free acquisition.",
    }, verify(data, count, controls, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

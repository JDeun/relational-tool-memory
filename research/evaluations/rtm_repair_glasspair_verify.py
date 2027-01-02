"""R6996. Audit symmetric input reversals and reconstruct all 31 readers."""

import numpy as np
import rtm_repair_glass_verify as glass
import rtm_repair_glasspair_policy as src

io, PINS = src.io, src.PINS
DEST = src.file(6996, "verify")
MODES = ("split", "shared", "signal")
SHAPE = (64, 2, 2, 2, 2, 2)


def components(plane):
    """Separate polarity responses first, then combine the two displays."""
    if plane.shape != SHAPE or not np.isfinite(plane).all():
        raise ValueError("Missing signed coordinates")
    x = plane.astype(float)
    single = (x - x[:, :, :, ::-1]) / 2
    center = x.mean(axis=3, keepdims=True)
    odd = (single + single[:, ::-1, ::-1]) / 2
    off = (center - center[:, ::-1, ::-1]) / 2
    even = np.broadcast_to(off, x.shape)
    original = (x - x[:, ::-1, ::-1, ::-1]) / 2
    if not np.allclose(original, odd + even, atol=1e-12, rtol=0):
        raise ValueError("Inconsistent display decomposition")
    return np.stack([original, odd, even]).reshape(3, 1024, 2), single


def direct(raw, order, ticket):
    """Average within displays before comparing order-specific A/B margins."""

    def difference(x):
        delta = x[..., 0] - x[..., 1]
        return delta[ticket, order] - delta[ticket, 1 - order]

    stacked = np.stack(
        [glass.paired.read(raw, k + "Logits", (128, 2)) for k in ("blank", "route")]
    )
    status = glass.paired.read(raw, "statusLogits", (256, 2)).reshape(64, 2, 2, 2)
    return difference(stacked.mean(0).reshape(64, 2, 2)), difference(status.mean(2))


def decode(raw, grid, routes):
    # Rebuild the first fifteen methods independently of the R6991 policy.
    initial = glass.decode(raw, grid, routes)
    order, strong, pos, ticket, z = np.indices(glass.paired.PANEL)
    display = np.where(order == strong, pos, 1 - pos)
    d, u = 2 * display - 1, 2 * pos - 1
    exact = np.stack([u, u * (2 * z - 1)], -1)
    margins = np.empty((16, len(grid), *glass.paired.PANEL))
    bits = np.broadcast_to(exact, (*margins.shape, 2)).astype(np.int8)
    parts = []
    for k, name in enumerate(MODES):
        logits = glass.paired.read(raw, name + "Logits", (1024, 2)).reshape(SHAPE)
        local = logits.mean(3)
        local = local[..., 0] - local[..., 1]
        plane = glass.paired.read(raw, name + "Plane", (1024, 2)).reshape(SHAPE)
        part, single = components(plane)
        parts.append(part)
        odd = part[1].reshape(SHAPE)
        for g, h in enumerate(grid):
            reaction = 1 - z if h < 0 else z
            point = (ticket, order, display, pos, reaction)
            undo = np.array([1, -1 if h < 0 else 1])
            bits[k, g] = np.sign(odd[point]) * undo
            bits[3 + k, g] = bits[k, g]
            bits[9 + k, g] = np.sign(single[point]) * undo
            current = local[ticket, order, display, reaction]
            other = local[ticket, 1 - order, 1 - display, reaction]
            margins[k, g] = margins[6 + k, g] = current - other
            margins[3 + k, g] = initial[1][k, g]
            margins[9 + k, g] = current
    blank, status = direct(raw, order, ticket)
    margins[12:14] = blank
    margins[14:] = status
    roles = glass.paired.vote(margins)
    reader = roles.astype(float)
    reader[[13, 15]] = np.tanh(margins[[13, 15]] / 4)
    choice = glass.paired.decide(grid[:, None, None, None, None, None], d, reader, bits)
    joined = [
        np.concatenate([old, new])
        for old, new in zip(initial, (choice, roles, bits), strict=True)
    ]
    return (*joined, np.stack(parts))


def diagnostic(parts):
    """Count sign errors per coordinate over all unweighted flat observations."""
    _, _, _, pos, z = np.unravel_index(np.arange(1024), SHAPE[:-1])
    truth = (2 * pos - 1)[:, None] * np.stack([np.ones_like(z), 2 * z - 1], axis=1)
    wrong = np.sign(parts) != truth
    rescued = (wrong[:, :, 0] & ~wrong[:, :, 1]).sum(-2)
    return {
        "amplitude": abs(parts).mean(-2),
        "errors": wrong.sum(-2),
        "rescued": rescued,
        "introduced": (~wrong[:, :, 0] & wrong[:, :, 1]).sum(-2),
    }


def verify(data, count, controls, captures, policy, score):
    side = glass.requested(data)
    latent = glass.archive.latent(
        count, glass.path_signs(data), glass.archive.activation(count)
    )
    grid, columns, joint = glass.control_mass(controls)
    if not np.array_equal(controls["grid"], policy["grid"]):
        raise ValueError("Changed belief grid")
    choice, role, bits, parts = [
        np.stack(x)
        for x in zip(
            *(decode(raw, grid, data["route"]) for raw in captures), strict=True
        )
    ]
    for key, want in (("choice", choice), ("role", role), ("bits", bits)):
        if not np.array_equal(policy[key], want[:, :, columns]):
            raise ValueError(f"Incorrect {key} table")

    def error(source, key, values):
        return abs(glass.paired.read(source, key, values.shape) - values)

    errors = {"partsError": error(policy, "parts", parts).max(-2)}
    for key, want in diagnostic(parts).items():
        if key == "introduced":
            if not np.array_equal(score[key], want):
                raise ValueError("Incorrect newly introduced sign errors")
        else:
            errors[key + "Error"] = error(score, key, want)
    # Only the design world and simultaneous inversion, with free acquisition.
    panel = glass.paired.expected(side, latent, joint[[0, 10], 0], choice, role, bits)
    for key, want in panel.items():
        errors[key + "Error"] = error(score, key, want).max(3)
    worst = max(v.max() for v in errors.values())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Signed component or forecast mismatch")
    return {
        **errors,
        "maxError": np.asarray(worst),
        "checked": np.asarray(panel["rate"].size),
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
    policy = io.load(src.file(6994, "policy"), PINS[6994])
    score = io.load(src.file(6995, "score"), PINS[6995])
    return {
        "run": 6996,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6985, 6988, 6989, 6990, 6994, 6995)],
        "layout": "Rebuild the within-display odd and even response before combining displays. Reconstruct all 31 readers and latent setting, role and sign accuracy for free acquisition under the design and common failure. Checked counts individual ticket rates.",
    }, verify(data, count, controls, captures, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

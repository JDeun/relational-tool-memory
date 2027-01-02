"""R6789. Verify the common-gate ceiling by replaying realized paired rewards."""

import numpy as np
import rtm_repair_cautious_data as cautious
import rtm_repair_ceiling_bound as src
import rtm_repair_crossbody_score as old
import rtm_repair_gatehold_data as held

io, PINS = src.io, src.PINS
DEST = src.file(6789, "verify")
SHAPE = (2, 2, 2, 2, 2, 4)
SIGN = (2, 7, 8, 2, 48, 4, 2, 16)


def boundary(off, internal, direct, edge, count):
    """Return the unmodified ceiling and optimal gains before and at count."""
    n = edge.size
    if (
        not n
        or not all(a.shape == edge.shape for a in (off, internal, direct))
        or not np.isin([off, internal, direct], (-1, 0, 1)).all()
        or not np.isfinite(edge).all()
        or np.max(np.abs(edge)) > 1 + src.EPS
        or not isinstance(count, (int, np.integer))
        or not 0 <= count <= n + 1
    ):
        raise ValueError("Invalid action, probability or proposed number of changes")
    # Conditional success is 0.8275 on the right side and 0.4 on the wrong
    # side. A zero action splits the outcome equally between the two sides.
    plus = (1 + edge.astype(float)) / 2

    def reward(a):
        correct = np.where(a > 0, plus, np.where(a < 0, 1 - plus, 0.5))
        return 0.8275 * correct + 0.4 * (1 - correct)

    base, original, control = map(reward, (off, internal, direct))

    def paired(on):
        enable = on > control
        return np.where(enable, on, base), np.where(enable, control, base)

    left, right = paired(original)
    best_left, best_right = paired(np.maximum(reward(1), reward(-1)))
    extra = ((best_left - left) - (best_right - right)).ravel()
    upper = left.mean() - right.mean()

    def with_changes(k):
        if not k:
            return upper
        # Select exactly k candidate rows. Recompute both reader scores with
        # this gate instead of accumulating sorted theoretical increments.
        selected = np.zeros(n, bool)
        selected[np.argpartition(extra, n - k)[-k:]] = True
        selected = selected.reshape(edge.shape)
        return (
            np.where(selected, best_left, left).mean()
            - np.where(selected, best_right, right).mean()
        )

    k = int(count)
    before = with_changes(max(0, k - 1))
    at = with_changes(min(n, k))
    if k and before + src.EPS >= src.TARGET:
        raise ValueError("Fewer changes would suffice")
    if k <= n and at + src.EPS < src.TARGET:
        raise ValueError("Claimed change count does not reach the target")
    return upper, before, at


def verify(sign, margin, edge, upper, needed):
    """Check one backbone in one wording panel, keeping both seeds separate."""
    if (
        sign.shape != SIGN
        or sign.dtype.kind != "i"
        or margin.shape != SIGN
        or not np.isfinite(margin).all()
        or edge.shape != (48, 4, 2, 16)
        or upper.shape != SHAPE[2:]
        or needed.shape != upper.shape
        or needed.dtype.kind not in "iu"
        or not np.isfinite(upper).all()
    ):
        raise ValueError("Unexpected margins or bound arrays")
    np.testing.assert_array_equal(sign, (margin > 0).astype(np.int8) - (margin < 0))
    result = np.empty((*upper.shape, 3))
    for seed, cond, pop, comparison in np.ndindex(upper.shape):
        votes = sign[seed, :, :, 0, :, cond, pop]
        law = np.broadcast_to(edge[:, cond, pop], votes[0].shape)
        idx = (seed, cond, pop, comparison)
        result[idx] = boundary(
            votes[0], votes[1], votes[comparison + 2], law, needed[idx]
        )
    np.testing.assert_allclose(upper, result[..., 0], rtol=0, atol=src.EPS)
    result[..., 0] = abs(upper - result[..., 0])
    return result


def report():
    bound = io.load(src.DEST, PINS[6788])
    if bound["upper"].shape != SHAPE or bound["needed"].shape != SHAPE:
        raise ValueError("Expected two wording panels and two backbones")
    edge = old.targets(io.load(old.data.DEST, PINS[6672]))[0]
    result = np.empty((*SHAPE, 3))
    for panel, (data, freeze) in enumerate(((held, 6741), (cautious, 6779))):
        sign = io.load(data.file(freeze, "freeze"), PINS[freeze])["sign"]
        if sign.shape != (2, *SIGN):
            raise ValueError("Incomplete frozen choices")
        for model, name in enumerate(old.data.NAMES):
            run = freeze - 2 + model
            margin = io.load(data.file(run, "apply-" + name), PINS[run])["margin"]
            result[panel, model] = verify(
                sign[model],
                margin,
                edge,
                bound["upper"][panel, model],
                bound["needed"][panel, model],
            )
    sources = (6596, 6598, 6672, 6739, 6740, 6741, 6777, 6778, 6779, 6788)
    return {
        "run": 6789,
        "registration": src.REG,
        "freeze": PINS[6779],
        "sources": [PINS[n] for n in sources],
        "layout": (
            "Panel, model, seed, condition, population, direct reader. Absolute "
            "ceiling error and verified optimal gaps at one fewer change and at "
            "the reported count. Both counts clipped to the available 0..6144 cases."
        ),
    }, {"upperError": result[..., 0], "before": result[..., 1], "at": result[..., 2]}


if __name__ == "__main__":
    io.save(DEST, *report())

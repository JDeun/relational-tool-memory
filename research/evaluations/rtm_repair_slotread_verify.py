"""R6915. Independently reconstruct request sides and audit single-order rates."""

import numpy as np
import rtm_repair_dispatchgate_verify as moments
import rtm_repair_slotread_data as src

io, PINS = src.io, src.PINS
DEST = src.file(6915, "verify")


def requested(data):
    """Match the request text to a tool without replaying the pairing seed."""
    from rtm_repair_slotread_queries import EN, KO
    from rtm_repair_slotread_tools import DESCRIPTIONS

    lookup = {
        prefix + text: tool
        for prefix, queries in (("Request: ", EN), ("요청: ", KO))
        for tool, rows in enumerate(queries)
        for text in rows
    }
    prompts, pair, route = data["prompt"], data["pair"], data["route"]
    if (
        len(lookup) != 48
        or prompts.shape != (96, 2)
        or pair.shape != (48, 2)
        or route.shape != (48, 2)
        or pair.dtype.kind not in "iu"
        or not np.isin(pair, np.arange(8)).all()
        or np.any(pair[:, 0] == pair[:, 1])
    ):
        raise ValueError("Incomplete or ambiguous candidates")

    side = []
    for tools, displays, routes in zip(pair, prompts[48:], route, strict=True):
        direct, reverse = (p.splitlines() for p in displays)
        if len(direct) < 3 or direct[2:] != reverse[2:]:
            raise ValueError("Mismatched requests")
        for order, row, r in zip(
            (tools, tools[::-1]), (direct, reverse), routes, strict=True
        ):
            x, y = (DESCRIPTIONS[i] for i in order)
            header = [f"Option: {desc}. State: pending" for desc in (x, y)]
            if row[:2] != header or r.splitlines()[:3] != [
                f"A. {x}",
                f"B. {y}",
                row[2],
            ]:
                raise ValueError("Mismatched candidates or display order")
        target = lookup.pop(direct[2], None)
        if target is None or target not in tools:
            raise ValueError("Unknown, repeated or missing requested tool")
        side.append(int(target == tools[1]))
    return np.asarray(side)


def expected(flip, choice, side):
    if choice.shape != (2, 10, 2, 2, 48, 4) or not np.isin(choice, [-1, 0, 1]).all():
        raise ValueError("Invalid decision table")
    if choice[:, 9].any() or not (choice[:, 6] == moments.SIGNS.T[:, None, :]).all():
        raise ValueError("Unexpected oracle placeholder or strong control")
    weak = moments.moments(flip)
    actions = choice.copy()
    actions[:, 9] = moments.SIGNS[:, side].T
    return np.stack(
        [moments.by_moment(actions[:, :, order], side, weak) for order in (0, 1)],
        axis=2,
    )


def verify(data, policy, score):
    side = requested(data)
    if not np.array_equal(side, score["side"]):
        raise ValueError("Requested side mismatch")
    outputs = data["outputs"]
    if outputs.shape != (8, 3, 2) or np.any(outputs[..., 0] == outputs[..., 1]):
        raise ValueError("Non-identifying operation output")
    rates = expected(data["flip"], policy["choice"], side)
    # Average over the two displays and three relations in trusted mode.
    trusted = rates[:, :, :, :, 0].mean(axis=(2, 3))
    mean = trusted.mean(axis=-1)
    leave = []
    for removed in range(8):
        kept = [i for i, pair in enumerate(data["pair"]) if removed not in pair]
        if len(kept) != 36:
            raise ValueError("Unbalanced endpoint deletion")
        avg = trusted[:, :, kept].mean(axis=-1)
        leave.append(avg[:, 0] - avg[:, 1:8].max(axis=1))

    def error(key, replay):
        saved = score[key]
        if saved.shape != replay.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(replay - saved)

    rate_error = error("rate", rates)
    mean_error = error("mean", mean)
    leave_error = error("leave", np.stack(leave))
    worst = max(rate_error.max(), mean_error.max(), leave_error.max())
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Signed moment or deletion mismatch")
    return {
        "rateError": rate_error.max(axis=(3, 4, 5)),
        "meanError": mean_error,
        "leaveError": leave_error,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rates.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(src.DEST, PINS[6910])
    policy = io.load(src.file(6913, "policy"), PINS[6913])
    score = io.load(src.file(6914, "score"), PINS[6914])
    return {
        "run": 6915,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6910, 6913, 6914)],
        "layout": "Request sides recovered from both displays. Signed-moment maximum errors by backbone, reader and order, plus errors in trusted means and eight endpoint deletions. Checked counts only individual rates.",
    }, verify(data, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6947. Rebuild all reference signs, action cells and latent hit rates."""

import numpy as np
import rtm_repair_canary_data as data_src
import rtm_repair_canary_verify as replay
import rtm_repair_echo_law as law
import rtm_repair_readref_policy as src

io, PINS = data_src.io, data_src.PINS
DEST = src.file(6947, "verify")


def rebuild(raw, conditional):
    if (
        raw.shape != (2, 3, 1024, 3)
        or not np.isfinite(raw).all()
        or conditional.shape != (2, 2)
        or not np.isfinite(conditional).all()
    ):
        raise ValueError("Invalid readout features or conditional means")
    # The two adjacent signs are u,z, not u,v. Flipping u alone at fixed
    # z therefore reverses both encoded bits (u,v).
    on, off, blank = raw.transpose(1, 0, 2, 3).reshape(3, 2, 64, 2, 2, 2, 2, 3)
    wrong = on[..., ::-1, :]
    opposite = on[..., ::-1, :, :]
    previous = np.concatenate((off[:, -1:], off[:, :-1]), axis=1)
    truth = np.array([[[-1, 1], [-1, -1]], [[1, -1], [1, 1]]], dtype=np.int8)
    bits = np.empty((2, 9, 64, 2, 2, 2, 2, 2), np.int8)
    for i, (first, second) in enumerate(
        ((on, off), (off, off), (wrong, off), (on, opposite), (on, previous))
    ):
        x, y = first[..., :2], second[..., :2]
        bits[:, i] = (x > y).astype(np.int8) - (x < y).astype(np.int8)
    bits[:, 5:] = truth
    bit = ((bits == truth) + 0.5 * (bits == 0)).mean(axis=(2, 3, 4, 5, 6))

    def both(values):
        r = values[..., 2]
        # Same ticket, u and z. Flip both displayed order and displayed sign.
        return (r - r[:, :, ::-1, ::-1, :, :]) / 2

    r = np.stack(
        [x[..., 2] for x in (on, off, wrong, on, on, on)]
        + [both(off), both(blank), both(on)],
        axis=1,
    )
    u, v = bits[..., 0], bits[..., 1]
    rows = np.vstack((conditional[0], conditional.mean(0), conditional[1]))
    a, b = np.moveaxis(rows[1 + u * v], -1, 0)
    d = np.array([-1.0, 1.0])[:, None, None]
    # Correct the sign of the displayed-side contrast before reconstructing
    # the two possible roles of the requested tool.
    p = d * r.clip(-1, 1)
    margin = ((u + p) * a + (u - p) * b) / 2
    choices = np.zeros((2, 9, 2, 2, 2, 64, 2), dtype=np.int8)
    for order, strong, observed in np.ndindex(2, 2, 2):
        displayed = observed if strong == order else 1 - observed
        z = margin[:, :, :, order, displayed, observed, :]
        choices[:, :, order, strong, observed] = np.where(
            abs(z) <= 1e-12, 0, np.sign(z)
        )
    return bits.reshape(2, 9, 1024, 2), choices, bit


def verify(data, count, policy, score):
    side, _ = replay.requested(data)
    sign, choice, bit = rebuild(policy["raw"], data["mean"])
    if not np.array_equal(sign, policy["sign"]):
        raise ValueError("Wrong evidence sign or matched reference")
    if not np.array_equal(choice, policy["choice"]):
        raise ValueError("Wrong intervention decision")
    padded = np.zeros(replay.PANEL, dtype=np.int8)
    padded[:, :9] = choice
    rate = replay.expected(count, padded, side)[:, :9]
    mean = rate.mean((2, 3, 4, 5, 6))

    def error(key, expected):
        saved = score[key]
        if saved.shape != expected.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(saved - expected)

    rate_error = error("rate", rate)
    mean_error = error("mean", mean)
    bit_error = error("bit", bit)
    worst = max(x.max() for x in (rate_error, mean_error, bit_error))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Latent decision or bit mismatch")
    return {
        "rateError": rate_error.max((2, 3, 4, 5, 6)),
        "meanError": mean_error,
        "bitError": bit_error,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "signs": np.asarray(sign.size),
        "decisions": np.asarray(choice.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(data_src.DEST, PINS[6933])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.DEST, PINS[6945])
    score = io.load(src.file(6946, "score"), PINS[6946])
    return {
        "run": 6947,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6945, 6946)],
        "layout": "Compare raw matched readouts and reconstruct all nine actions. Recover requested tool from text and enumerate the archived and current episodes. Checked counts individual expected rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

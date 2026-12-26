"""R6956. Replay paired sign reversals and intervention accuracy."""

import numpy as np
import rtm_repair_echo_law as law
import rtm_repair_relayflip_policy as src
import rtm_repair_relaytest_data as data_src
import rtm_repair_relaytest_verify as replay
from rtm_repair_canary_verify import PANEL

io, PINS = data_src.io, data_src.PINS
DEST = src.file(6956, "verify")


def rebuild(raw, conditional):
    if (
        raw.shape != (2, 5, 1024, 3)
        or not np.isfinite(raw).all()
        or conditional.shape != (2, 2)
        or not np.isfinite(conditional).all()
    ):
        raise ValueError("Invalid relay readouts or conditional means")
    # The four binary axes after ticket are display, d, u, z. Holding
    # z fixed when reversing u also reverses v = u*z.
    panel = raw.reshape(2, 5, 64, 2, 2, 2, 2, 3)
    truth = np.array([[[-1, 1], [-1, -1]], [[1, -1], [1, 1]]], np.int8)
    bits = np.empty((2, 8, 64, 2, 2, 2, 2, 2), np.int8)
    request = np.empty(bits.shape[:-1])
    for method, source in enumerate((0, 1, 2, 3, 0, 0, 0, 4)):
        first = panel[:, source]
        if method == 5:
            first = first[..., ::-1, :]
        if method == 4:
            second = first[:, :, :, :, ::-1, :, :]
            request[:, method] = first[..., 2]
        else:
            second = first[:, :, ::-1, ::-1, ::-1, :, :]
            request[:, method] = (first[..., 2] - second[..., 2]) / 2
        if method == 6:
            bits[:, method] = truth
        else:
            a, b = first[..., :2], second[..., :2]
            bits[:, method] = (a > b).astype(np.int8) - (a < b).astype(np.int8)
    bit = ((bits == truth) + 0.5 * (bits == 0)).mean(axis=(2, 3, 4, 5, 6))
    u, v = bits[..., 0], bits[..., 1]
    # Unknown z uses an equal mix of both potential observations.
    rows = np.vstack((conditional[0], conditional.mean(0), conditional[1]))
    a, b = np.moveaxis(rows[1 + u * v], -1, 0)
    d = np.array([-1.0, 1.0])[:, None, None]
    contrast = d * request.clip(-1, 1)
    margin = ((u + contrast) * a + (u - contrast) * b) / 2
    choices = np.zeros((2, 8, 2, 2, 2, 64, 2), dtype=np.int8)
    for order, strong, observed in np.ndindex(2, 2, 2):
        displayed = observed if strong == order else 1 - observed
        value = margin[:, :, :, order, displayed, observed, :]
        choices[:, :, order, strong, observed] = np.where(
            abs(value) <= 1e-12, 0, np.sign(value)
        )
    return bits.reshape(2, 8, 1024, 2), choices, bit


def verify(data, count, policy, score):
    side, _ = replay.requested(data)
    replay.check_library(data)
    sign, choice, bit = rebuild(policy["raw"], data["mean"])
    if not np.array_equal(sign, policy["sign"]):
        raise ValueError("Wrong reversed evidence or reference")
    if not np.array_equal(choice, policy["choice"]):
        raise ValueError("Wrong relay prediction")
    padded = np.zeros(PANEL, dtype=np.int8)
    padded[:, :8] = choice
    rate = replay.expected(count, padded, side)[:, :8]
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
    data = io.load(data_src.DEST, PINS[6948])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.DEST, PINS[6954])
    score = io.load(src.file(6955, "score"), PINS[6955])
    return {
        "run": 6956,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6948, 6954, 6955)],
        "layout": "Reconstruct sign pairs and eight actions from the original ticket, display, d, u and z axes. Check library returns and enumerate latent old and current episodes. Checked counts individual rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

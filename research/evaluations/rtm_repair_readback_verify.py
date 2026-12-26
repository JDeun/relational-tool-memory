"""R6944. Replay sign diagnostics on matched interventions and latent decisions."""

import numpy as np
import rtm_repair_canary_data as data_src
import rtm_repair_canary_verify as intervention
import rtm_repair_echo_law as law
import rtm_repair_readback_policy as src

io, PINS = data_src.io, data_src.PINS
DEST = src.file(6944, "verify")


def diagnostic(decoded, side):
    if (
        decoded.shape != (2, 1024, 3)
        or not np.isfinite(decoded).all()
        or side.shape != (64,)
        or not np.isin(side, [0, 1]).all()
    ):
        raise ValueError("Bad diagnostic scores or requested side")
    # Each row after the ticket, order and first displayed sign d has
    # four cells (u,z) = (--,-+,+-,++). Their v=u*z labels are +--+.
    cells = decoded.reshape(2, 64, 2, 2, 4, 3)
    truth = np.empty((64, 2, 2, 4, 3), np.int8)
    truth[..., 0] = [-1, -1, 1, 1]
    truth[..., 1] = [1, -1, -1, 1]
    truth[..., 2] = np.where(side[:, None] == np.arange(2), 1, -1)[:, :, None, None]
    correct = cells * truth
    bit = ((correct > 0) + 0.5 * (correct == 0)).mean((1, 2, 3, 4))
    # Varying u alone reverses z, while varying v alone fixes u.
    paired = np.empty((2, 2))
    for bit_id, (positive, negative) in enumerate((([2, 3], [1, 0]), ([0, 3], [1, 2]))):
        values = cells[..., bit_id]
        hi = values[..., positive]
        lo = values[..., negative]
        paired[:, bit_id] = ((hi > lo) + 0.5 * (hi == lo)).mean((1, 2, 3, 4))
    return bit, paired


def verify(data, count, policy, score):
    side, _ = intervention.requested(data)
    choice = policy["choice"]
    if choice.shape != (2, 8, 2, 2, 2, 64, 2):
        raise ValueError("Invalid action panel")
    padded = np.zeros(intervention.PANEL, dtype=choice.dtype)
    padded[:, :8] = choice
    rate = intervention.expected(count, padded, side)[:, :8]
    mean = rate.mean((2, 3, 4, 5, 6))
    bit, paired = diagnostic(policy["decoded"], side)

    def error(key, expected):
        saved = score[key]
        if saved.shape != expected.shape or not np.isfinite(saved).all():
            raise ValueError(f"Malformed {key} panel")
        return abs(expected - saved)

    rate_error = error("rate", rate)
    mean_error = error("mean", mean)
    bit_error = error("bit", bit)
    paired_error = error("paired", paired)
    worst = max(a.max() for a in (rate_error, mean_error, bit_error, paired_error))
    if not np.isfinite(worst) or worst > 1e-12:
        raise ValueError("Readback audit mismatch")
    return {
        "rateError": rate_error.max((2, 3, 4, 5, 6)),
        "meanError": mean_error,
        "bitError": bit_error,
        "pairedError": paired_error,
        "maxError": np.asarray(worst),
        "checked": np.asarray(rate.size),
        "passed": np.asarray(True),
    }


def report():
    data = io.load(data_src.DEST, PINS[6933])
    count = io.load(law.DEST, PINS[6926])["count"]
    policy = io.load(src.DEST, PINS[6942])
    score = io.load(src.file(6943, "score"), PINS[6943])
    return {
        "run": 6944,
        "registration": src.REG,
        "sources": [PINS[n] for n in (6926, 6933, 6942, 6943)],
        "layout": "Recover the requested side from the question. Replay all actions via separate archived and current latent episodes and compare absolute signs and matched u,v interventions. Checked counts individual expected rates.",
    }, verify(data, count, policy, score)


if __name__ == "__main__":
    io.save(DEST, *report())

"""R6360. Allocate one observation to a shared record or a current request."""

import numpy as np
import rtm_repair_dual_trust as trust

io = trust.io
data = trust.data
PINS = trust.PINS
policy = trust.policy
REG = "689507f5f6103ba301568ee7e518fadba63fe724"
ERROR = np.array([0.10, 0.35, 0.45])
SIZES = np.array([16, 64, 256])
DEST = data.file(6360, "select")


def maximum(priority, sizes):
    """Probability of selecting each type after sampling a group with replacement."""
    values = np.asarray(priority)
    sizes = np.asarray(sizes)
    if (
        not np.isfinite(values).all()
        or not values.shape[-1]
        or sizes.ndim != 1
        or sizes.dtype.kind not in "iu"
        or np.any(sizes < 1)
    ):
        raise ValueError("Invalid types or group sizes")
    n = values.shape[-1]
    order = values.argsort(axis=-1, kind="stable")
    sorted_values = np.take_along_axis(values, order, -1)
    different = np.diff(sorted_values, axis=-1) != 0
    edge = np.ones((*values.shape[:-1], 1), bool)
    low = np.maximum.accumulate(
        np.where(np.concatenate([edge, different], -1), np.arange(n), 0), axis=-1
    )
    end = np.where(np.concatenate([different, edge], -1), np.arange(1, n + 1), n)
    high = np.minimum.accumulate(end[..., ::-1], axis=-1)[..., ::-1]
    weight = (
        (high[..., None, :] / n) ** sizes[:, None]
        - (low[..., None, :] / n) ** sizes[:, None]
    ) / (high - low)[..., None, :]
    return np.take_along_axis(weight, order.argsort(axis=-1)[..., None, :], -1)


def posterior(law, error):
    offered = np.stack([law * (1 - error), law[np.arange(64) ^ 1] * error])
    seen = offered.sum((0, 2))
    return seen, offered.sum(-1) / seen, law[:, 1] / law.sum(-1)


def reward(choice, focus, episode, cases):
    # Axes end in observed history, ticket, linkage. Focus is the probability
    # of topic zero. Reversing either link reverses that channel's topic.
    flip = episode[:, None] * cases[:, 0] + (1 - episode[:, None]) * cases[:, 1]
    risk0 = (
        focus[..., None] * (1 - flip[:, None, :])
        + (1 - focus[..., None]) * flip[:, None, :]
    )
    correct = np.where(choice, 1 - risk0, risk0)
    return 0.4 + 0.4275 * correct


def calculate(scores, cases, law, error):
    seen, weight, episode = posterior(law, error)
    estimated = trust.shrink(scores, law.sum(-1), error)
    by_history = np.moveaxis(estimated, -1, -3)
    focus = 1 / (1 + np.exp(-by_history[..., 0].clip(-50, 50)))
    current = by_history < 0
    frozen = np.moveaxis(scores < 0, -1, -3)
    unverified = verified = 0.0
    for b in (0, 1):
        true = np.arange(64) ^ b
        w = weight[b, :, None, None]
        unverified = unverified + w * reward(current, focus, episode[true], cases)
        verified = verified + w * reward(
            frozen[..., true, :, :], focus, episode[true], cases
        )
    priority = (1 - unverified).reshape(*unverified.shape[:-2], -1)
    saved = (maximum(priority, SIZES) * priority[..., None, :]).sum(-1) / SIZES
    gain = (verified - unverified).mean((-1, -2))
    audit = gain[..., None] > saved
    return {
        "probability": seen,
        "base": current,
        "risk": priority,
        "record": gain,
        "current": saved,
        "audit": audit,
    }


def report():
    a = io.load(data.DEST, PINS[6347])
    raw = io.load(policy.DEST, PINS[6352])
    law = io.load(policy.previous.ex.dev.DEST, PINS[6311])["law"].mean(0)
    np.testing.assert_array_equal(a["cases"][0], [0, 0])
    outputs = [calculate(raw["scores"], a["cases"], law, error) for error in ERROR]
    return {
        "run": 6360,
        "registration": REG,
        "arms": policy.ARMS,
        "sources": [PINS[k] for k in (6311, 6347, 6352)],
        "layout": "Error rate, model, seed, policy, observed history, followed by group sizes or ticket and linkage. Higher residual risk has priority. The shared history decision is made before seeing any current probes. Mean higher/lower changes are 0.6 and 0.1725.",
    }, {
        "error": ERROR,
        "sizes": SIZES,
        **{k: np.stack([o[k] for o in outputs]) for k in outputs[0]},
    }


if __name__ == "__main__":
    io.save(DEST, *report())

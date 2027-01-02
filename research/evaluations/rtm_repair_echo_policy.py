"""R6927. Freeze actions and contingent answers without requested tool IDs."""

import numpy as np
import rtm_repair_echo_data as src
import rtm_repair_slotrepeat_policy as read

io, PINS = src.io, src.PINS
DEST = src.file(6927, "policy")
EPS = 1e-12


def weaker(probability):
    if (
        probability.shape != (2, 5, 2, 64, 2)
        or not ((probability >= 0) & (probability <= 1)).all()
    ):
        raise ValueError("Missing per-display request probabilities")
    out = np.empty((2, 5, 2, 2, 2, 64))
    for strong, positive in np.ndindex(2, 2):
        # R6922 stores the probability of the canonical first by canonical
        # conflict (-,+), (+,-). Orientation is the actual observed A sign.
        first = probability[..., positive ^ strong]
        out[:, :, :, strong, positive] = 1 - first if strong == 0 else first
    return out


def pick(scores):
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite conditional utility")
    return (scores >= scores.max(-1, keepdims=True) - EPS).argmax(-1)


def plan(law, weak):
    if not ((weak >= 0) & (weak <= 1)).all():
        raise ValueError("Invalid probability")
    mass, first, mu = (law[k] for k in ("mass", "first", "mu"))
    weight = np.stack((1 - weak, weak), axis=-1)
    current = first.mean(0)
    answers = []
    values = []
    decisions = []
    fees = np.r_[0.0, np.full(9, src.FEE)]
    for drift in src.DRIFT:
        # The first check is informative about the original cause only.
        later = (1 - drift) * mu + drift * mu[::-1]
        joint = np.stack([current, np.einsum("caz,ct->azt", mass, later) / 2], axis=2)
        signed = np.einsum("...i,azpi->...azp", weight, joint)
        action = np.where(signed < -EPS, -1, 1).astype(np.int8)
        per_phase = (1 + (signed * action).sum(-2)) / 2
        reward = np.stack(
            [per_phase[..., 0] + (n - 1) * per_phase[..., 1] for n in src.HORIZON]
        )
        answers.append(np.broadcast_to(action, (2, *action.shape)))
        values.append(reward)
        decisions.append(
            np.stack([1 + pick(reward[..., 1:]), pick(reward - fees)], axis=-1).astype(
                np.int8
            )
        )
    return {
        "weak": weak,
        "answer": np.stack(answers),
        "value": np.stack(values),
        "which": np.stack(decisions),
    }


def report():
    law = io.load(src.file(6926, "law"), PINS[6926])
    prediction = io.load(read.DEST, PINS[6922])
    weak = weaker(prediction["probability"])
    return {
        "run": 6927,
        "registration": src.REG,
        "sources": [PINS[6922], PINS[6926]],
        "actions": src.ACTIONS,
        "methods": read.METHODS,
        "layout": "Switch assumption, horizon, backbone, semantic reader, display, stronger side, polarity of stronger, ticket. Actions, (-,+) receipt, (first,later) normalized sign. Value in correct answers before costs. Which gives forced and cost-sensitive probe. One archived R6922 display per decision.",
    }, plan(law, weak)


if __name__ == "__main__":
    io.save(DEST, *report())

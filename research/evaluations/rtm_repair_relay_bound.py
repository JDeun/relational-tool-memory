"""R6758. Label-free action disagreement bounds for the four joint relay probes."""

import numpy as np
import rtm_repair_relay_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6758, "bound")
MODELS = ("qwen", "gemma")
CONTROLS = ("tangent", "additive", "fixed")
JOINT = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.int8)
SPAN = 0.4275


def balanced(raw):
    """Undo option placement and average the two displayed A minus B margins."""
    return (raw[0::2] - raw[1::2]) / 2


def measure(logits, fixed, slope):
    """One backbone. No answer keys or action rewards enter the comparison."""
    for x, shape in (
        (logits, (48, 9, 2)),
        (fixed, (48, 4, 2)),
        (slope, (48, 2)),
    ):
        if x.shape != shape or x.dtype.kind != "f" or not np.isfinite(x).all():
            raise ValueError("Expected finite relay logits and origin derivatives")
    logits, fixed, slope = (
        x.astype(np.float64, copy=False) for x in (logits, fixed, slope)
    )
    margin = balanced(logits[..., 0] - logits[..., 1])
    constant = balanced(fixed[..., 0] - fixed[..., 1])
    gradient = balanced(slope)
    origin = margin[:, :1]
    tangent = origin + gradient @ JOINT.T
    # Signed single-arm *measurements*, not an assumption of odd symmetry.
    relation = margin[:, np.where(JOINT[:, 0] > 0, 1, 2)]
    episode = margin[:, np.where(JOINT[:, 1] > 0, 3, 4)]
    additive = relation + episode - origin
    control = np.stack((tangent, additive, constant), -1)
    actual = margin[:, 5:, None]
    # Signs encode probabilities of choosing the original first option as
    # (1 + sign) / 2. Their absolute difference bounds any binary utility
    # advantage after multiplication by the largest possible utility gap.
    disagreement = np.abs(np.sign(actual) - np.sign(control)) / 2
    delta = np.abs(actual[..., 0] - constant)
    if not np.isfinite(control).all() or not np.isfinite(delta).all():
        raise ValueError("Nonfinite balanced relay contrasts")
    return {
        "margin": margin,
        "gradient": gradient,
        "control": control,
        "disagreement": disagreement,
        "median": np.median(delta),
        "medianByAction": np.median(delta, axis=0),
        "bound": SPAN * disagreement[::2].mean((0, 1)),
        "boundByAction": SPAN * disagreement[::2].mean(0),
    }


def report():
    io.load(src.file(6757, "verify"), PINS[6757])
    data = io.load(src.DEST, PINS[6754])
    np.testing.assert_array_equal(data["order"], np.tile([0, 1], 24))
    np.testing.assert_array_equal(data["role"], np.tile([0, 0, 1, 1], 12))
    rows = []
    for n, name in enumerate(MODELS, 6755):
        run = io.load(src.file(n, name), PINS[n])
        rows.append(measure(run["logits"], run["fixed"], run["slope"]))
    return {
        "run": 6758,
        "registration": REG,
        "sources": [PINS[k] for k in (6754, 6755, 6756, 6757)],
        "models": MODELS,
        "controls": CONTROLS,
        "joint": JOINT.tolist(),
        "span": SPAN,
        "layout": (
            "Model first. Margin contains 24 questions by nine interventions, "
            "starting with replay at zero, relation +/-, episode +/- and four "
            "joint writes. Gradient holds two signed, position-balanced slopes. "
            "Control and disagreement are question by joint action by control. "
            "Disagreement counts one changed sign and half a tie transition. "
            "Median is the absolute joint versus fixed margin gap pooled over "
            "24 questions and four actions. Bound by control is the maximum "
            "utility span times mean disagreement over the 12 recovery questions "
            "and four actions. ByAction leaves the four combinations separate."
        ),
    }, {key: np.stack([row[key] for row in rows]) for key in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())

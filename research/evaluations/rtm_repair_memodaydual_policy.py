"""R8536. Lock the two complete reader families before any test labels."""

import numpy as np
import rtm_repair_memodaydual_data as data
from rtm_repair_memodaycontext_policy import _days, _model, _signs


def scores(raw):
    """Three fitted paths, two single-slot edits, and their additive control."""
    joint = raw["dual_logits"]
    if joint.shape != (3, 3, 256, 32, 8):
        raise ValueError("Missing dual readouts")
    without_a, without_b, base = (
        raw["dual_noEpisode"],
        raw["dual_noRelation"],
        raw["logits"][:, 3],
    )
    if not all(t.shape == (3, 256, 32, 8) for t in (without_a, without_b, base)):
        raise ValueError("Unexpected intervention axes")
    # Two isolated edits each contain the baseline, so count it just once.
    additive = without_a.astype(np.float64) + without_b.astype(np.float64) - base
    values = np.concatenate(
        (joint, np.stack((without_a, without_b, additive), axis=1)), axis=1
    )
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite scores")
    return values


def report():
    orders = data.read(8533)
    test = _days(orders["test"], (32, 2))
    signs = _signs(orders["train"], orders["trainY"])
    choices, ridge = [], []
    for n in (8534, 8535):
        raw = data.read(n)
        scalar, margins = _model(raw, test, signs)
        if not np.array_equal(
            raw["logits"][:, 3],
            np.broadcast_to(raw["logits"][:, 3, :, :1], (3, 256, 32, 8)),
        ):
            raise ValueError("Off state depends on the order")
        choices.append(np.concatenate((scalar, scores(raw).argmax(-1)), axis=1))
        ridge.append(margins)
    return {
        "run": 8536,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8533, 8534, 8535)],
        "models": data.MODELS,
        "arms": data.ARMS,
        "seeds": data.SEEDS,
        "layout": "Models by seeds by 19 methods by shuffled prompts by orders. First 13 are the scalar study with role contrast, followed by internal, external and direct vector writes, no episode, no relation and additive. Additive logits use both single edits minus one unmodified baseline in float64.",
    }, {"prediction": np.stack(choices), "ridge": np.stack(ridge), "signs": signs}


if __name__ == "__main__":
    data.io.save(data.file(8536, "policy"), *report())

"""R9523. Freeze all reader outputs before choosing sites or seeing test labels."""

import numpy as np
import rtm_repair_memodaytailgate_fit as detector
import rtm_repair_memodaytailpair_data as pair
from rtm_repair_memodaymixfit_fit import blend, heads
from rtm_repair_memodayreflect_linear import predict


def decode(raw, reader, gate):
    width = raw["x"].shape[-1]
    if (
        any(raw[k].shape != (2, 64, 4, width) for k in ("x", "z", "h"))
        or raw["shifted"].shape != (2, 9, 64, 4, width)
        or not all(np.isfinite(raw[k]).all() for k in ("x", "z", "h", "shifted"))
    ):
        raise ValueError("Expected intact endpoints and nine paired shifts")

    def read(rows, name):
        return np.stack([predict(x, reader, name) for x in rows])

    margin = predict(detector.features(raw["x"]), gate, "relevant")
    x = read(blend(raw["x"]), "avgX")
    z = read(blend(raw["z"]), "avgZ")
    fallback = x[4]
    use = margin > 0
    nonneutral = np.arange(9)[:, None, None] != 4

    def contrast(delta):
        return np.where(nonneutral & (delta != 0), delta, fallback)

    # Subtract the unedited mean in reader coordinates as in R9498.
    opened = np.stack(
        [
            contrast(read(states, name) - read(raw[key], name).mean(0))
            for states, key, name in zip(
                raw["shifted"], ("z", "h"), ("avgZ", "tail"), strict=True
            )
        ]
    )
    scores = np.empty((10, 9, 64, 4))
    scores[:2] = np.where(use, opened, fallback)
    scores[2] = fallback
    for arm, base in ((3, x), (4, z)):
        scores[arm] = np.where(use, contrast(base - base[4]), fallback)
    scores[5:7] = x, z
    scores[7] = opened[0]
    scores[8] = scores[0, ::-1]
    # R9524 selects either endpoint here from the prior sign only.
    scores[9] = scores[0]
    if not all(np.isfinite(a).all() for a in (scores, margin, opened)):
        raise ValueError("Nonfinite reader outputs")
    return {
        "scores": scores.reshape(10, 9, 16, 16),
        "margin": margin.reshape(16, 16),
        "opened": opened.reshape(2, 9, 16, 16) > 0,
    }


def report():
    import rtm_repair_memodayearlygate_data as m

    reader, gate = pair.read(9486), detector.read(9497)
    decoded = [
        decode(m.read(9521 + i), heads(reader, i), heads(gate, i)) for i in range(2)
    ]
    return {
        "run": 9523,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9486, 9497, 9521, 9522)],
        "arms": m.ARMS,
        "layout": (
            "FP64 scores by model, arm, trust tick, context and item. Positive is Yes. "
            "Relevance margin by model, context and item. Open decisions use the early "
            "and terminal shifts even if relevance is nonpositive. Both fall back to "
            "the x midpoint at neutral trust or zero response. No evaluation labels or histories."
        ),
    }, {key: np.stack([a[key] for a in decoded]) for key in decoded[0]}


if __name__ == "__main__":
    import rtm_repair_memodayearlygate_data as m

    m.io.save(m.file(9523, "policy"), *report())

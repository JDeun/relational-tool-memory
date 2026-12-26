"""R9498. Ignore source preference if this question appears unaffected."""

import numpy as np
import rtm_repair_memodaytailgate_fit as m
from rtm_repair_memodaymixfit_fit import heads
from rtm_repair_memodayreflect_linear import predict


def choose(scores, gate):
    if (
        scores.shape != (10, 9, 16, 16)
        or gate.shape != (16, 16)
        or gate.dtype != np.bool_
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected aligned margins and a Boolean relevance decision")
    fallback = scores[6, 4]
    active = gate & (np.arange(9)[:, None, None] != 4)

    def contrast(arm):
        delta = scores[arm] - (scores[2] if arm in (0, 1) else scores[arm, 4])
        return np.where(active & (delta != 0), delta, fallback)

    shift = contrast(0)
    return np.stack(
        [
            shift,
            contrast(1),
            np.broadcast_to(fallback, shift.shape),
            contrast(3),
            contrast(6),
            contrast(7),
            scores[0],
            scores[6],
            scores[7],
            shift,
        ]
    )


def report():
    params = m.read(9497)
    margins = np.stack(
        [
            predict(
                m.features(m.pair.read(9487 + i)["x"]), heads(params, i), "relevant"
            ).reshape(16, 16)
            for i in (0, 1)
        ]
    )
    source = m.pair.read(9489)["scores"]
    return {
        "run": 9498,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9487, 9488, 9489, 9497)],
        "arms": m.ARMS,
        "layout": "Frozen relevance margin, signed answers by arm, trust tick, context, question-language-edge. At non-neutral trust and positive relevance take the nonzero score change from neutral. Default to equal-weight x. No history or evaluation labels.",
    }, {
        "margin": margins,
        "scores": np.stack([choose(source[i], margins[i] > 0) for i in (0, 1)]),
    }


if __name__ == "__main__":
    m.io.save(m.file(9498, "policy"), *report())

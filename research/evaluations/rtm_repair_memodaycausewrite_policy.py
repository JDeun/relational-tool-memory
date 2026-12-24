"""R9624. Freeze predictions of all paths before assigning target correctness."""

import numpy as np
import rtm_repair_memodaycausewrite_data as m
from rtm_repair_memodaycausewrite_routes import routes


def assemble(raw):
    pred, old = raw["pred"], raw["legacy"]
    if (
        pred.shape != (3, 10, 3, 16, 16)
        or old.shape != (6, 3, 16, 16)
        or not np.isfinite(pred).all()
        or not np.isfinite(old).all()
    ):
        raise ValueError("Expected full finite bank and graded scores")
    banks = pred.transpose(1, 0, 2, 3, 4)

    def constant(row):
        return np.broadcast_to(row, banks[0].shape)

    return np.stack(
        (
            *banks,
            constant(pred[2, 0]),
            banks[0, [1, 0, 2]],
            constant(pred[2, 0]),
            banks[0, :, ::-1],
            *(constant(row) for row in old),
            constant(pred[2, 3]),
            constant(pred[2, 4]),
            constant(pred[0, 0]),
            constant(pred[1, 0]),
        )
    )


def report():
    decisions = routes(m.read(9618))
    scores = np.stack([assemble(m.read(n)) for n in (9622, 9623)])
    return {
        "run": 9624,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9618, 9622, 9623)],
        "arms": m.ARMS,
        "layout": "Model, path, explanation (cache error, real change, equal likelihood), direction (right, neutral, left), context, item. All use observed hard direction except prior, which uses the pooled bank and historical source. No target join.",
    }, {"scores": scores, **decisions}


if __name__ == "__main__":
    m.io.save(m.file(9624, "policy"), *report())

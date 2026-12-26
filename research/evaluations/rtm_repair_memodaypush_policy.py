"""R8817. Lock individual room choices and the separate two-cache control."""

import numpy as np
import rtm_repair_memodaypush_data as data
from rtm_repair_memodayonestate_policy import _choose, _digits


def freeze(scores, math_scores, allowed):
    """Decode each branch without the source bit, source order or answer labels."""
    for values, shape in ((scores, (64, 9, 4, 8)), (math_scores, (64, 9, 8))):
        if (
            values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise ValueError("Expected finite digit scores for each of nine branches")
    _digits(allowed, 4)
    pred = _choose(scores, allowed[:, None])

    # Subtract in float64. Resolve a tie separately in each direction so
    # both choices prefer the smaller room number when the margin is flat.
    copies = scores[:, 1:3].astype(np.float64, copy=False)
    margin = copies[:, 0] - copies[:, 1]
    contrast = _choose(np.stack((margin, -margin), axis=1), allowed[:, None])
    return {
        "pred": pred,
        "contrast": contrast,
        "arithmetic": math_scores.argmax(-1).astype(np.int64, copy=False),
    }


def report():
    allowed = np.sort(data.read(8813)["future"], axis=-1)
    source = data.read(8814)["choice"]
    if (
        source.shape != (64,)
        or source.dtype.kind not in "iu"
        or not np.isin(source, [0, 1]).all()
    ):
        raise ValueError("Expected one locked tool choice per policy")
    rows = []
    for n in (8815, 8816):
        raw = data.read(n)
        rows.append(freeze(raw["scores"], raw["mathScores"], allowed))
    return {
        "run": 8817,
        "registration": data.REG,
        "arms": data.ARMS,
        "sources": [data.PINS[n] for n in range(8813, 8817)],
        "layout": (
            "Pred uses model, policy, branch, reservation. Contrast replaces branch "
            "with copy A minus B and copy B minus A. Arithmetic predictions use all "
            "eight digits. Source stores the previously chosen tool, separate from decoding."
        ),
    }, {
        **{key: np.stack([row[key] for row in rows]) for key in rows[0]},
        "source": source.astype(np.int64, copy=True),
    }


if __name__ == "__main__":
    data.io.save(data.file(8817, "policy"), *report())

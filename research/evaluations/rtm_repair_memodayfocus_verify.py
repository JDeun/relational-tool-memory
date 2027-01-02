"""R8708. Reconstruct the new and previous responses and verify the comparison."""

import numpy as np
import rtm_repair_memodayfocus_data as data
from rtm_repair_memodayfocus_grade import recount
from rtm_repair_memodaysubject_verify import evaluate


def report():
    meta, out = evaluate(data, 8702, recount)
    ep = data.read(8703)
    score = data.read(8707)
    reference = data.prior.read(8682)
    np.testing.assert_array_equal(ep["trainY"], reference["trainY"])
    for i, name in enumerate(data.MODELS):
        np.testing.assert_array_equal(
            ep[name + "_internal_v"], reference[name + "_internal_v"]
        )
        np.testing.assert_array_equal(
            ep[name + "_original"], data.prior.read(8683 + i)["w"]
        )
        raw = data.read(8704 + i)
        if raw["loss"].shape != (3, 2, 384) or not np.isfinite(raw["loss"]).all():
            raise AssertionError("Missing paired training steps")
        # The previous signed decoder's choice must come from its own activations.
        logits = raw["previousLogits"]
        delta = logits[..., 0] - logits[..., 1]
        np.testing.assert_array_equal(delta[..., 0] - delta[..., 1], raw["previous"])
    improved = []
    for i in range(2):
        gain = score["rate"][i, :, 0] - score["rate"][i, :, 17]
        lower = score["interval"][i, :, 16, 0]
        improved.append(
            gain[0] >= 0.02
            and gain[1] >= 0.04
            and lower[0] > 0
            and lower[1] > 0
            and lower[2] > -0.01
        )
    np.testing.assert_array_equal(score["focusGain"], improved)
    out["focusGain"] = out["valid"] & np.array(improved)
    meta["sources"] = [data.PINS[n] for n in (8682, 8683, 8684, *range(8702, 8708))]
    meta["layout"] = (
        "18 panels, native logits, original training signs, prior decoder weights, distinct family resampling within each language, cost and scientific gates."
    )
    return meta, out


if __name__ == "__main__":
    data.io.save(data.file(8708, "verify"), *report())

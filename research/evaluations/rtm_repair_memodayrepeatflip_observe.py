"""R8850. Open terminal outcomes only after choices lock."""

import numpy as np
import rtm_repair_memodayrepeatflip_data as data


def report():
    policy = data.read(8849)
    hidden = data.generate(1)
    np.testing.assert_array_equal(
        policy["seen"], np.where(policy["calls"], hidden["probe"][:, None], -1)
    )
    severe, mild = hidden["probe"] != hidden["source"]
    if (mild & ~severe).any() or (
        (mild ^ severe) & (hidden["regime"] != 3)[..., None]
    ).any():
        raise ValueError("Perturbations outside the high error segment")
    np.testing.assert_array_equal(
        policy["continuousSeen"],
        np.where(policy["continuousCalls"], hidden["probe"][:, None], -1),
    )
    return {
        "run": 8850,
        "registration": data.REG,
        "sources": [data.PINS[8848], data.PINS[8849]],
        "layout": "Latent source, matched probe results at 75/40 percent peak error and regime labels for evaluation.",
    }, hidden


if __name__ == "__main__":
    data.io.save(data.file(8850, "observe"), *report())

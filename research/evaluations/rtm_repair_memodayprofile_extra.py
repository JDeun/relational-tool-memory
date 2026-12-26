"""R8547. Reuse the first frozen readers without labels from the timed task."""

import numpy as np
import rtm_repair_memodaykeys_data as prior
import rtm_repair_memodayprofile_data as data


def report():
    locked = prior.read(8543)
    out = {}
    for j, name in enumerate(data.MODELS):
        src = prior.read(8541 + j)
        keys = ["s0_internal_", "k0_internal_", "k0_direct_"]
        if j == 0:
            keys.append("s0_binary_")
        weights = {key: v for key, v in src.items() if key.startswith(tuple(keys))}
        weights["center"] = src["h"][:128].mean(0)
        if j:
            x = src["final"][:128].astype(np.float64)
            weights["mu"] = x.mean(0)
            x -= weights["mu"]
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            weights["ridge"] = x.T @ np.linalg.solve(
                x @ x.T + np.eye(128), locked["signs"]
            )
            # Positive normalization at test time cannot change the sign.
            s = (src["final"][128:].astype(np.float64) - weights["mu"]) @ weights[
                "ridge"
            ]
            np.testing.assert_array_equal(s >= 0, locked["ridge"][j, 3] >= 0)
        out.update({name + "_" + k: v for k, v in weights.items()})
    return {
        "run": 8547,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8541, 8542, 8543, 8546)],
        "seed": prior.SEEDS[0],
        "layout": "Frozen weights and training centers. Store the Gemma ridge predictor as one linear map in double precision. No test predictions.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8547, "extra"), *report())

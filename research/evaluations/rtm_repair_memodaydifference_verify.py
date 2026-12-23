"""R8752. Scalar readout and exact gate comparisons against prior decisions."""

import numpy as np
import rtm_repair_memodaydifference_data as data
from rtm_repair_memodaydifference_check import reconstruct
from rtm_repair_memodaydifference_stats import recount


def report():
    obs, ep, old = map(data.prior.read, (8743, 8744, 8748))
    policy, score = data.read(8750), data.read(8751)
    eq = np.testing.assert_array_equal
    eq(policy["allowed"], np.sort(obs["future"], axis=2))
    for i in range(2):
        pred = reconstruct(data.prior.read(8745 + i)["scores"], obs["future"])
        eq(pred, policy["pred"][i])
        values = recount(pred, obs["future"], ep["choice"], old["target"])
        for k, v in values.items():
            np.testing.assert_allclose(score[k][i], v, rtol=1e-12, atol=1e-12)
        for key in ("joint", "complete", "instructed"):
            eq(values[key][0, [4, 0, 2]], old[key][i])
        eq(values["truth"][0, [4, 0, 2]], old["truth"][i, [0, 2, 3]])
        assert np.all((pred[1, ..., None] == obs["future"][:, :, None, :]).any(-1))
    return {
        "run": 8752,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8743, 8744, 8745, 8746, 8748, 8750, 8751)],
        "layout": "Rebuilt predictions and resampling by independent loops. Both models required for each mask.",
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "improved": score["improved"].all(0),
        "criteria": score["criteria"].all(0),
    }


if __name__ == "__main__":
    data.io.save(data.file(8752, "verify"), *report())

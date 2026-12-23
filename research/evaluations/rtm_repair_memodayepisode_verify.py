"""R8673. Recover every history and compare live outcomes to saved predictions."""

import numpy as np
import rtm_repair_memodayepisode_data as data
from rtm_repair_memodayepisode_recount import restore
from rtm_repair_memodaystatus_verify import verify


def report():
    out = verify(data, 8667, 866701, restore)
    lock, score = data.read(8671), data.read(8672)
    for i in range(2):
        np.testing.assert_array_equal(lock["subject"], data.permutation() % 4 // 2)
        raw = data.read(8669 + i)
        v = raw["previousLogits"]
        delta = v[..., 0] - v[..., 1]
        np.testing.assert_array_equal(delta[..., 0] - delta[..., 1], raw["previous"])
    passed = (score["delta"][:, :, 8].min(axis=1) >= 0.05) & (
        score["interval"][:, :, 8, 0].min(axis=1) > 0
    )
    np.testing.assert_array_equal(score["episode"], passed)
    out.update(episode=passed & out["valid"], ambiguous=lock["unknown"].sum())
    return {
        "run": 8673,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8668, 8673)],
        "layout": "Check every archived response, current status, reconstructed reader and previous frozen logits. Repeat native and timing checks after transforming both status coordinates.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8673, "verify"), *report())

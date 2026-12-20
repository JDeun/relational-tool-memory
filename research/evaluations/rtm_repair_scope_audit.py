"""R6300. Audit paired scope reversals, channel trust and corrected histories."""

import numpy as np
import rtm_repair_center_verify as old
import rtm_repair_scope_score as score
import rtm_repair_stream_check as ref

policy = score.policy
io = score.io
PINS = score.PINS
data = score.data
DEST = data.file(6300, "audit")


def decompose(prediction, pairs):
    # Pair columns follow truth order. A classifier may pick the same tool
    # twice or change its mind in exactly the wrong direction.
    responses = prediction[..., pairs].astype(int)
    code = 2 * responses[..., 0] + responses[..., 1]
    return np.stack([(code == k).sum(-1) for k in (1, 2, 0, 3)], -1)


def report():
    x = io.load(policy.DEST, PINS[6298])
    y = io.load(score.DEST, PINS[6299])
    z = io.load(score.previous.DEST, PINS[6290])
    b = io.load(policy.previous.train.DEST, PINS[6274])
    trace = io.load(data.previous.stream.DEST, PINS[6271])
    stages = old.edit(trace, b)
    primary = x["scores"][:, :, 0]
    replay = np.stack([primary[..., i] for i in stages])
    np.testing.assert_array_equal(replay[0], replay[2])
    payments = ref.expected(y["topic"], z["cases"], replay < 0, z["law"])
    np.testing.assert_allclose(payments[0], y["success"][:, :, 0], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(payments[0], payments[2])
    dif = x["choice"] != x["choice"][:, :, :1]
    frequencies = np.einsum("msanlh,eh->msae", dif, z["law"].sum(-1)) / (48 * 4)
    response = decompose(x["semantic"] < 0, y["pairs"])
    np.testing.assert_array_equal(response[..., 0], y["paired"])
    np.testing.assert_array_equal(
        2 * response[..., 0] + response[..., 2:].sum(-1), y["hits"]
    )
    correct = (x["semantic"] < 0) == y["topic"]
    old_correct = correct[:, :, 1]
    new_correct = correct[:, :, 0]
    changes = np.stack(
        [(new_correct & ~old_correct).sum(-1), (old_correct & ~new_correct).sum(-1)], -1
    )
    return {
        "run": 6300,
        "registration": data.REG,
        "sources": [PINS[n] for n in (6271, 6274, 6290, 6298, 6299)],
        "layout": "Response counts by model, seed, arm then both right, both wrong, always first, always second. Choice disagreement with primary weighted by each world. Changes count fixed and newly broken topics. Recovery by stage, model, seed and world.",
    }, {
        "response": response,
        "different": frequencies,
        "changes": changes,
        "editedChoices": ((replay[0] < 0) != (replay[1] < 0)).sum((-3, -2, -1)),
        "recovery": payments.mean((-3, -2)),
    }


if __name__ == "__main__":
    io.save(DEST, *report())

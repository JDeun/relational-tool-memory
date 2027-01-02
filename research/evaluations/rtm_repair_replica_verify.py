"""R6601. Independently sum true tool outcomes for every trajectory and reader."""

import numpy as np
import rtm_repair_replica_score as score
import rtm_repair_replica_transfer as transfer
from test_repair_drift_reward import reference

io = score.io
PINS = score.PINS
DEST = score.data.file(6601, "verify")


def report():
    y = io.load(score.DEST, PINS[6596])
    z = io.load(score.stream.DEST, PINS[6590])
    a = io.load(score.data.DEST, PINS[6587])
    u = io.load(score.policy.DEST, PINS[6595])
    extra = io.load(transfer.DEST, PINS[6599])
    src = score.stream.mass
    mass = io.load(src.DEST, PINS[6441])
    tools = io.load(src.previous.score.prior.DEST, PINS[6402])
    topic = np.zeros(48, int)
    topic[y["pairs"][:, 1]] = 1
    np.testing.assert_array_equal(topic, y["topic"])
    choice = u["choice"]
    main = choice.reshape(*choice.shape[:2], -1, *choice.shape[4:])
    picks = np.concatenate([main, u["auto"]], axis=2)
    path = y["path"]
    expected = np.concatenate(
        [path.reshape(*path.shape[:2], -1, *path.shape[4:]), y["auto"]], axis=2
    )
    errors = []
    transferred = []
    for c, ids in enumerate(z["clean"]):
        ticket = z["ticket"][c]
        row = picks[:, :, :, c : c + 1]
        result = reference(
            row, ticket, topic, a["family"], tools["point"], mass["cases"], ids
        )
        errors.append(abs(result[:, :, :, 0] - expected[:, :, :, c]))
        if c >= 5:
            ix = np.where(~z["offered"][c])[2].reshape(*ticket.shape[:2], 360)
            clean = np.take_along_axis(ids, ix[..., None], axis=-2)
            obs = np.take_along_axis(ticket, ix, axis=-1)
            sampled = np.take_along_axis(
                row[:, :, : main.shape[2]], ix[None, None, None, None], axis=-1
            )
            score_free = reference(
                sampled, obs, topic, a["family"], tools["point"], mass["cases"], clean
            )
            target = extra["path"][0, ..., c - 5, :, :]
            transferred.append(abs(score_free.reshape(target.shape) - target))
    error = np.stack(errors, axis=3)
    free = np.stack(transferred, axis=4)
    for value in (error, free):
        np.testing.assert_allclose(value, 0, rtol=0, atol=1e-12)
    return {
        "run": 6601,
        "registration": score.data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[i] for i in (6402, 6441, 6587, 6590, 6595, 6596, 6599)],
        "layout": "Absolute path error using R6402 actual point rewards and R6441 scenario-conditioned clean histories. All control readers and prompt gates, plus unpaid positions on the two substitution panels.",
    }, {"error": error, "free": free}


if __name__ == "__main__":
    io.save(DEST, *report())

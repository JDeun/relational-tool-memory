"""R9000. Freeze all five source rules and diagnose local corrections."""

import numpy as np
import rtm_repair_memodaypriority_data as data
from rtm_repair_memodaymigration_policy import BITS, posterior
from rtm_repair_memodaypriority_fit import features, signals


def direct(h, actions, replies, rate):
    # Given the historical order, either receipt can be the reliable one.
    same = (h[..., None, :] > 0) == BITS
    count = same.sum(-1)
    prior = 0.5 * (
        rate**count * (1 - rate) ** (8 - count)
        + (1 - rate) ** count * rate ** (8 - count)
    )
    return posterior(prior, actions, replies[..., 1] == replies[..., 2])


def decide(obs, params):
    history, actions, y = (obs[k] for k in ("history", "actions", "observed"))

    def evaluate(h, v, mode="learned"):
        return 1 / (1 + np.exp(-(features(h, v, mode) @ params)))

    h, v = signals(history, actions, y)
    out = [evaluate(h, v, k) for k in data.ARMS[:3]]
    progress = [evaluate(*signals(history, actions, y, t)) for t in range(4)]
    np.testing.assert_array_equal(progress[-1], out[1])
    copy = y.copy()
    counter = np.zeros_like(h)
    for g in range(8):
        row = copy[:, :, g, 0, :]
        saved = row.copy()
        row[..., 2] = row[..., 0] + row[..., 1] - row[..., 2]
        alt = evaluate(*signals(history, actions, copy))
        counter[:, :, g] = alt[:, :, g]
        other = np.arange(8) != g
        np.testing.assert_array_equal(alt[:, :, other], out[1][:, :, other])
        row[:] = saved
        np.testing.assert_array_equal(
            evaluate(*signals(history, actions, copy)), out[1]
        )
    for rates in ((0.9,) * 3, data.RATES):
        out.append(
            np.stack(
                [direct(h[r], actions, y[r], rate) for r, rate in enumerate(rates)]
            )
        )
    return {
        "prob": np.stack(out, axis=2).reshape(3, -1, 5, 64),
        "progress": np.stack(progress).reshape(4, 3, -1, 64),
        "counter": counter.reshape(3, -1, 64),
    }


def report():
    return {
        "run": 9000,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8998, 8999)],
        "arms": data.ARMS,
        "layout": "Held-out probability by regime, world, arm, policy. Learned progress with zero through three probes. Reversed first probe of each group, isolated and restored separately.",
    }, decide(data.read(8998), data.read(8999)["params"])


if __name__ == "__main__":
    data.io.save(data.file(9000, "policy"), *report())

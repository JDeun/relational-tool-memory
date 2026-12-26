"""R6562. Verify timed selections against per-arm live and cached replays."""

import numpy as np
import rtm_repair_drift_data as data

io = data.io
PINS = data.PINS
DEST = data.file(6562, "replay")
REG = "172369ff9605492d999b9aceee8f9642b7677fbd"


def report():
    a = io.load(data.DEST, PINS[6532])
    z = io.load(data.file(6536, "trust"), PINS[6536])
    parts = io.load(data.file(6552, "channels"), PINS[6552])["arms"]
    weights = io.load(data.file(6546, "belief"), PINS[6546])["weight"]
    log = []
    for m, name in enumerate(("qwen", "gemma")):
        replay = io.load(data.file(6560 + m, "live-" + name), PINS[6560 + m])
        stored = io.load(data.file(6553 + m, "apply-" + name), PINS[6553 + m])
        index = replay["ids"]
        expected = []
        for tool in range(6):
            ticket = np.flatnonzero(a["family"] == tool)[0]
            for arm in range(3):
                x = parts[arm][z["observed"][2, 0]].sum(-1) * weights[m, 0, 2, 0]
                hit = np.ravel((z["ticket"][0] == ticket) & (x != 0).all(-1))
                p, t = divmod(int(np.flatnonzero(hit)[0]), x.shape[1])
                expected.append((arm, ticket, p, t))
        np.testing.assert_array_equal(index, expected)
        actual = np.stack(
            [stored["margin"][:, arm, 2, 0, p, t] for arm, _, p, t in index], 1
        )
        live = replay["live"]
        err = abs(live - replay["cached"])
        margin = (
            live[..., 0, 0] - live[..., 0, 1] - live[..., 1, 0] + live[..., 1, 1]
        ) * 0.5
        gap = abs(margin - actual)
        changes = replay["changed"]
        if not np.isfinite(changes).all() or changes.min() <= 0:
            raise ValueError("Missing response to source reversal")
        np.testing.assert_allclose(err, 0, rtol=0, atol=0.001)
        np.testing.assert_allclose(gap, 0, rtol=0, atol=0.001)
        log.append(
            {
                "error": err,
                "margin": gap,
                "changes": changes,
                "choice": np.sign(margin) != np.sign(actual),
            }
        )
    return {
        "run": 6562,
        "registration": REG,
        "sources": [PINS[i] for i in (6532, 6536, 6546, 6552, 6553, 6554, 6560, 6561)],
        "layout": "By model, seed, specimen in tool-major then arm order. Live logit errors, order-balanced live versus chronological margin gap, response under each individual perturbation, decision sign mismatch.",
    }, {k: np.stack([x[k] for x in log]) for k in log[0]}


if __name__ == "__main__":
    io.save(DEST, *report())

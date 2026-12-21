"""R6694. Allocate two trust forecasts to the same preselected history times."""

import numpy as np
import rtm_repair_retime_stream as src

SEED = 669302
PINS = src.PINS
io = src.io
search = src.search
DEST = src.file(6694, "evidence")


def sample(ticket):
    if ticket.shape != (2, 32, 720) or ticket.dtype.kind not in "iu":
        raise ValueError("Expected 64 paths")
    index = np.argsort(ticket, kind="stable", axis=-1).reshape(2, 32, 48, 15)
    rank = np.random.default_rng(SEED).integers(15, size=(2, 32, 48, 1))
    time = np.take_along_axis(index, rank, -1)[..., 0]
    np.testing.assert_array_equal(
        np.take_along_axis(ticket, time, -1), np.broadcast_to(np.arange(48), time.shape)
    )
    return time


def observed(selected, reply, ticket, seen, parts, setting):
    x = np.stack(
        [
            search.forecast(selected, reply, config)
            for config in (search.CONFIG[0], setting)
        ]
    )
    time = sample(ticket)
    g, p = np.ogrid[:2, :32]
    g = g[..., None]
    p = p[..., None]
    idx = seen[g, p, time]
    belief = x[:, :, g, p, time]
    history = parts[idx][None, None, :, :, :] * (1 - 2 * belief)[..., None]
    history = history.transpose(0, 4, 1, 2, 3, 5, 6)
    if history.shape != (2, 48, 4, 2, 32, 2, 2) or not np.isfinite(history).all():
        raise ValueError("Unexpected weighted evidence")
    return {"time": time, "belief": belief, "history": history}


def report():
    a = io.load(src.DEST, PINS[6693])
    setting = io.load(search.file(6687, "select"), PINS[6687])["setting"]
    v = io.load(
        io.ROOT / "rtm-autoresearch-6412-prefix-repair-reweight-channel.json",
        PINS[6412],
    )
    x = observed(
        a["selected"], a["reply"], a["ticket"], a["observed"], v["part"], setting
    )
    return {
        "run": 6694,
        "registration": src.REG,
        "seed": SEED,
        "sources": [PINS[k] for k in (6412, 6687, 6693)],
        "layout": "One common sampled time per ticket in every group and path. Before-check belief by trust rule, condition, population, path, ticket, source. History by trust rule, ticket, condition, population, path, source and channel. No clean action, damage label or current reply used for the current prediction.",
    }, x


if __name__ == "__main__":
    io.save(DEST, *report())

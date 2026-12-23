"""R8685. Lock original and paired decisions before unpacking current targets."""

import numpy as np
import rtm_repair_memodaystatus_ridge as ridge
import rtm_repair_memodaysubject_data as data
from rtm_repair_memodayepisode_policy import combine
from rtm_repair_memodayepisode_sql import factors
from rtm_repair_memodaystatus_policy import status
from rtm_repair_memodaysubject_reference import contrast
from rtm_repair_memodaysubject_swap import symmetric


def propose(raw, ep, text, hidden, role, swap):
    p = np.arange(256)
    seed = np.arange(3)[:, None, None, None]
    signs = status(ep, ep["newProbe"])
    history = factors(ep)
    index = combine(signs, history)
    values = raw["values"].argmax(-1)
    dates = ep["dates"]
    z = symmetric(raw["score"], swap)

    def read(table, idx=index, write=True):
        table = np.broadcast_to(table, z.shape)
        margins = table[seed, p[:, None, None], idx]
        day = np.where(margins >= 0, dates[:, 0, None], dates[:, 1, None])
        return values[seed, p[:, None, None], day] if write else day

    chosen = read(z)
    proposed = [chosen, read(symmetric(raw["direct"], swap), write=False)]
    grid = np.array(data.GRID).T
    for matrix in (hidden, text):
        for coef in matrix:
            proposed.append(read(symmetric(coef @ grid, swap), write=False))
    compiled = np.stack((z[..., 0], z[..., 1], -z[..., 1], -z[..., 0]), -1)
    proposed.extend(
        [
            np.broadcast_to(raw["off"].argmax(-1)[None, :, None, None], chosen.shape),
            read(raw["score"]),
            read(grid[0], write=False),
            read(z, combine(signs, np.ones_like(history))),
            read(z, combine(signs, factors(ep, damage=True))),
            read(z, combine(signs, factors(ep))),
            read(compiled, write=False),
        ]
    )
    for preference in role:
        proposed.append(read(grid[(preference < 0).astype(int)], write=False))
    return np.stack(proposed, axis=1)


def report():
    public, ep = data.read(8681), data.read(8682)
    y = ep["trainY"] @ np.array(data.GRID) / 4
    text = ridge.text(public["train"], public["test"], y)
    rows, states, roles = [], [], []
    for n in (8683, 8684):
        raw = data.read(n)
        hidden = ridge.hidden(raw["train"], raw["test"], y)
        role = contrast(
            public["train"],
            public["test"],
            raw,
            public["trainSwap"],
            public["swap"],
            ep["trainY"][:, 1],
        )
        rows.append(propose(raw, ep, text, hidden, role, public["swap"]))
        states.append(hidden)
        roles.append(role)
    return {
        "run": 8685,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8681, 8685)],
        "arms": data.ARMS,
        "layout": "Shuffled prompts. Only feature vectors cross the swap. All account observations and date writes use the original order. No current labels.",
    }, {
        "prediction": np.stack(rows),
        "hidden": np.stack(states),
        "text": text,
        "role": np.stack(roles),
    }


if __name__ == "__main__":
    data.io.save(data.file(8685, "policy"), *report())

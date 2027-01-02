"""R8661. Freeze date outputs before restoring test rules or account labels."""

import numpy as np
import rtm_repair_memodaystatus_data as data
import rtm_repair_memodaystatus_ridge as ridge
from rtm_repair_memodaystatus_sql import infer


def status(ep, probe):
    return infer(ep["base"], probe, ep["current"])


def address(s):
    if s.shape != (32, 4, 2) or not (np.abs(s) == 1).all():
        raise ValueError("Expected signed observations in two channels")
    return 2 * (s[..., 0] < 0).astype(int) + (s[..., 1] < 0)


def propose(raw, ep, text, hidden):
    grid = np.array(data.GRID)
    fresh = status(ep, ep["newProbe"])
    old = status(ep, ep["oldProbe"])
    wrong = np.where(ep["newProbe"] == ep["base"], (ep["base"] + 1) % 8, ep["base"])
    repaired = status(ep, ep["newProbe"].copy())
    dates = ep["dates"]
    outputs = raw["values"].argmax(-1)

    def read(z, s=fresh, write=True):
        scores = z[..., address(s)]
        chosen = np.where(scores >= 0, dates[:, 0, None], dates[:, 1, None])
        if write:
            return outputs[
                np.arange(3)[:, None, None, None], np.arange(256)[:, None, None], chosen
            ]
        return chosen

    z = raw["score"]
    chosen = read(z)
    proposed = [chosen, read(raw["direct"], write=False)]
    for matrix in (hidden, text):
        for coef in matrix:
            scores = np.broadcast_to(coef @ grid.T, z.shape)
            proposed.append(read(scores, write=False))
    compiled = np.stack([z[..., 0], z[..., 1], -z[..., 1], -z[..., 0]], axis=-1)
    proposed.extend(
        [
            np.broadcast_to(raw["off"].argmax(-1)[None, :, None, None], chosen.shape),
            read(z, write=False),
            read(z, old),
            read(z, np.ones_like(fresh)),
            read(z, status(ep, wrong)),
            read(z, repaired),
            read(compiled, write=False),
        ]
    )
    pred = np.stack(proposed, axis=1)
    if pred.shape != (3, len(data.ARMS), 256, 32, 4):
        raise ValueError("Invalid prediction panel")
    return pred


def report():
    public, ep = data.read(8657), data.read(8658)
    y = ep["trainY"] @ np.array(data.GRID) / 4
    text = ridge.text(public["train"], public["test"], y)
    states, predictions = [], []
    for i in (8659, 8660):
        raw = data.read(i)
        hidden = ridge.hidden(raw["train"], raw["test"], y)
        states.append(hidden)
        predictions.append(propose(raw, ep, text, hidden))
    return {
        "run": 8661,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in range(8657, 8661)],
        "arms": data.ARMS,
        "layout": "Shuffled notices. All synthetic states are still in observed order. No test target or hidden channel is used.",
    }, {"text": text, "hidden": np.stack(states), "prediction": np.stack(predictions)}


if __name__ == "__main__":
    data.io.save(data.file(8661, "policy"), *report())

"""R8645. Freeze every original source and date, without consulting test labels."""

import numpy as np
import rtm_repair_memodayboth_data as data
from rtm_repair_memodayboth_lex import margins


def write(score, pairs, table):
    """Replay the model's eight candidate writes at the selected current date."""
    if score.shape != (3, 512) or pairs.shape != (32, 2) or table.shape != (3, 512, 8):
        raise ValueError("Expected all seeds, dates and arrivals")
    choices = pairs.T[(score < 0).astype(int)]
    return table[np.arange(3)[:, None, None], np.arange(512)[:, None], choices]


def propose(raw, pairs, lex):
    joint = raw["u"] + raw["v"]

    def repeat(score):
        return np.broadcast_to(score, (3, 512))

    m = np.stack(
        [
            raw["margin"],
            raw["prior"],
            repeat(joint[:, 0]),
            repeat(raw["single"][:, 0]),
            raw["difference"],
            raw["shared"],
            repeat(joint[:, 1]),
            repeat(lex),
        ],
        axis=1,
    )
    if not np.isfinite(m).all():
        raise ValueError("Invalid continuous source scores")
    days = raw["values"].argmax(-1)
    pred = np.empty((3, len(data.ARMS), 512, 32), dtype=np.int64)
    for k in (0, 1, 4, 5):
        pred[:, k] = write(m[:, k], pairs, days)
    for k in (2, 3, 6, 8):
        pred[:, k] = pairs.T[(m[:, min(k, 7)] < 0).astype(int)]
    pred[:, 7] = raw["off"].argmax(-1)[None, :, None]
    actual = raw["timedPred"].transpose(1, 0, 2).reshape(4, 256)
    selected = pred[0, :4, np.arange(256), raw["timedOrder"].ravel()].T
    if actual.shape != selected.shape:
        raise ValueError("Unexpected measurement dimensions")
    return pred, m, (actual != selected).sum(1)


def report():
    public, ep = data.read(8641), data.read(8642)
    lexical = margins(public["train"], ep["label"], public["marked"])
    rows = [propose(data.read(n), ep["test"], lexical) for n in (8643, 8644)]
    out = {
        k: np.stack(x)
        for k, x in zip(
            ("prediction", "score", "timedChanges"),
            zip(*rows, strict=True),
            strict=True,
        )
    }
    return {
        "run": 8645,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8641, 8645)],
        "arms": data.ARMS,
        "scores": [k for k in data.ARMS if k != "off"],
        "layout": "Arrivals in shuffled order. Source signs fixed without test labels. Internal dates are replayed from the model.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8645, "policy"), *report())

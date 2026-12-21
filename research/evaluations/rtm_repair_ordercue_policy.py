"""R7336. Replace learned consistency with a visible response-order cue."""

import numpy as np
import rtm_repair_monitorfit_policy as p

io, PINS, H, peer = p.io, p.PINS, p.H, p.peer
REG = "421c3765574e182f8d2ae0fe2bba39c8017b67a7"
SOURCES = (*peer.base.IDS, 7324, 7321, 7327)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ordercue-{label}.json"


DEST = file(7336, "policy")


def cue(history, marks):
    history = np.asarray(history)
    if (
        history.shape != (64, 2)
        or marks.shape != (4, 64)
        or not np.isin(marks, (-1, 1)).all()
    ):
        raise ValueError("Incomplete receipts")
    labels = marks.reshape(4, 16, 4)
    x, y = history.reshape(16, 4, 2).transpose(2, 0, 1)
    if (
        (labels[..., :2] != -labels[..., 2:]).any()
        or (x[:, :2] != x[:, 2:]).any()
        or (y[:, :2] == y[:, 2:]).any()
    ):
        raise ValueError("Unpaired history")
    left = np.where(labels[..., :2] > 0, y[:, :2], y[:, 2:])
    right = np.where(labels[..., :2] < 0, y[:, :2], y[:, 2:])
    return ((left < right).sum(-1) == 1).astype(float)


def panels():
    return [*peer.base.load_data(), io.load(p.fresh.src.DEST, PINS[7324])]


def freeze(data, q, matches):
    lex = cue(data["historyExample"], data["receipt"][None] * H[:, np.arange(64) % 2])
    variants = np.stack([q, lex, np.full_like(q, 0.5), 1 - lex])
    mean = peer.fit()[1]
    return variants, np.concatenate(
        [peer.decisions(z, matches, mean)[..., :2] for z in variants], axis=-1
    )


def report():
    obs = p.observations()
    q, state = zip(
        *(
            freeze(d, x, m)
            for d, x, m in zip(panels(), obs["q"], obs["matches"], strict=True)
        ),
        strict=True,
    )
    return {
        "run": 7336,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Q variants learned, lexical, neutral, reversed lexical, each followed by adaptive and fixed peer decisions. No query values or answers enter the lexical test.",
    }, {"q": np.stack(q), "state": np.stack(state)}


if __name__ == "__main__":
    io.save(DEST, *report())

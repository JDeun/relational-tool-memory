"""R8368. Calibrate on training families and freeze actions for both replies."""

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillprobe_data as d
from rtm_repair_memobindroles_policy import stack
from rtm_repair_memopair_support import table
from rtm_repair_memostillscale_fit import fit

io, PINS, REG = d.io, d.PINS, d.REG
NAMES = (
    "calibrated",
    "fixed8",
    "keep",
    "free",
    "gap",
    "directHybrid",
    "directHidden",
    "directChar",
    "directFixed8",
)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memostillscale-{label}.json"


DEST = file(8368, "policy")


def decide(gate, j, scale):
    """Apply the training multipliers to the three frozen full-data readers."""
    rules = table()
    answers = np.arange(2)
    matches = rules[:, gate["choice"]].T[:, None] == answers[None, :, None]
    valid = gate["support"]
    history = np.stack((valid, ~valid), axis=1)
    kept = matches[:, None] & history[:, :, None]
    np.testing.assert_array_equal(kept.sum(axis=-1), 2)
    np.testing.assert_array_equal(kept[:, 0], gate["one"])

    # Request, history, first answer, reader, rule. The fourth reader gives
    # the fixed multiplier control exactly the same hybrid evidence.
    raw = gate["scores"][j]
    logits = np.concatenate((raw * scale[None, :, None], 8 * raw[:, :1]), axis=1)
    weighted = logits[:, None, None] + np.log(9.0) * kept[..., None, :]
    best = np.where(matches[:, None, :, None], weighted, -np.inf).argmax(-1)
    hybrid = raw[:, None, None, 0]
    restricted = np.where(kept, hybrid, -np.inf)
    free = np.where(matches[:, None], hybrid, -np.inf)
    keep = restricted.argmax(-1)
    plain = np.broadcast_to(free.argmax(-1), keep.shape)
    release = np.where(free.max(-1) - restricted.max(-1) > 0.20, plain, keep)
    live = np.stack((best[..., 0], best[..., 3], keep, plain, release), axis=-1)

    matches_slot = live[..., None] == gate["slot"][j, :, None, :, None]
    np.testing.assert_array_equal(matches_slot.sum(-1), 1)
    actual = gate["writes"][
        j,
        np.arange(256)[:, None, None, None],
        answers[None, None, :, None],
        matches_slot.argmax(-1),
    ]
    direct = rules[best[..., None], gate["states"][:, None, None, None, :]].astype(bool)
    return {
        "rule": np.concatenate((live, best), axis=-1),
        "actions": np.concatenate((actual, direct), axis=-2).swapaxes(-1, -2),
    }


def report():
    train = io.load(h.p.DEST, PINS[8350])["conditions"][:128]
    groups = io.load(d.DEST, PINS[8362])["trainGroup"]
    gate = io.load(h.DEST, PINS[8353])
    outputs = []
    for j in range(2):
        x, prior = h.raw(j)
        calibrated = fit(x["trainPrefix"], train, prior["trainLabel"], groups)
        outputs.append({**calibrated, **decide(gate, j, calibrated["scale"])})
    return {
        "run": 8368,
        "registration": REG,
        "sources": [PINS[n] for n in (8240, 8241, 8350, 8351, 8352, 8353, 8362)],
        "arms": NAMES,
        "layout": "Out-of-fold scores and losses on training clauses. Choices and actions by model, request, history, possible reply, displayed state for actions, and method.",
    }, stack(outputs)


if __name__ == "__main__":
    io.save(DEST, *report())

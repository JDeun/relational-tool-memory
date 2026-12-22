"""R8278. Repeat the one-check policy on the paired panel with the original bank."""

import numpy as np
import rtm_repair_memopair_data as p
from rtm_repair_memoauditwhich_policy import READERS, prepare
from rtm_repair_memodispute_policy import beliefs, direct
from rtm_repair_memostaleone_policy import controls

io, PINS, REG = p.io, p.PINS, p.REG


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopairroute-{label}.json"


DEST = file(8278, "policy")


def _paths(logits, blank, reported):
    """Bind the old-bank captures, excluding all partial-damage policy arms."""
    if logits.shape != (1024, 2, len(p.ARMS), 2) or not np.isfinite(logits).all():
        raise ValueError("Expected finite paired logits in original row order")
    values = logits.reshape(128, 8, 2, len(p.ARMS), 2).swapaxes(1, 2)

    def action(name, *, skip=False):
        a = values[..., p.ARMS.index(name), :]
        if skip:
            np.testing.assert_array_equal(a[:, 0], a[:, 1])
            a = a[:, 0]
        return (a[..., 1] > a[..., 0])[..., None]

    off = action("off", skip=True)
    off_both = np.repeat(off[:, None], 2, axis=1)
    past, current = [], []
    for i, name in enumerate(("clean", "flipped")):
        # A historical check decides which no-current-reply branch to use.
        past.append(
            np.concatenate((action(name + "Skip", skip=True), off, blank[i]), -1)
        )
        current.append(np.concatenate((action(name), off_both, reported[i] > 0), -1))
    return np.stack(past), np.stack(current)


def decode(d, x):
    args = x["emb"], d["bits"], d["train"]
    frozen = beliefs(*args)
    index, choice = x["staleIndex"], x["choice"][128:]
    np.testing.assert_array_equal(choice, frozen["choice"])
    gap, stored, clean, flipped = prepare(d, x["emb"], index, choice)
    reported = (
        direct(*args, choice, frozen["coeff"]),
        controls(*args, choice, index),
    )
    past, current = _paths(x["logits"], (clean, flipped), reported)
    return {
        "gap": gap,
        "audit": gap >= 1,
        "stored": np.stack((stored, ~stored)),
        "past": past,
        "current": current,
        "index": index,
        "choice": choice,
    }


def report():
    d = io.load(p.DEST, PINS[8272])
    rows = [
        decode(d, io.load(p.file(n, name), PINS[n]))
        for n, name in enumerate(p.MODELS, 8273)
    ]
    return {
        "run": 8278,
        "registration": REG,
        "sources": [PINS[n] for n in (8272, 8273, 8274)],
        "readers": READERS,
        "layout": "R8266 policy with 128 training cases. A full reversal of the nearest record preserves the original diagnostic. Past paths use no current reply.",
    }, {
        key: np.stack(
            [row[key] for row in rows], axis=int(key in ("stored", "past", "current"))
        )
        for key in rows[0]
    }


if __name__ == "__main__":
    io.save(DEST, *report())

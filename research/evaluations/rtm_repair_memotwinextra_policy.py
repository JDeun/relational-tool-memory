"""R8344. Freeze all gaps and their conditional actions without selected replies."""

import numpy as np
import rtm_repair_memotwintext_policy as text
from rtm_repair_memopair_support import table

h, io, PINS = text.h, text.io, text.PINS
REG = "5eef19c7910887178dc75b659af1e5d4305309fd"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memotwinextra-{label}.json"


DEST = file(8344, "policy")


def freeze(gate, z, j):
    row = (gate["states"] != gate["treechoice"][:, None]).argmax(1)
    values = z["scores"][j, np.arange(128), row, :4]
    possible = gate["treeone"][:, :, None]
    top = np.sort(np.where(possible, values[:, None], -np.inf), axis=-1)
    margin = top[..., 7] - top[..., 6]
    single = z["actions"][j][..., [0, 6, 7, 8, 9]]
    two = gate["two"][j]
    exact = table()[gate["treeresolved"][..., None], gate["states"][:, None, None, :]]
    return {
        "row": row,
        "margin": margin,
        "one": single,
        "two": np.concatenate(
            [two[..., None], np.repeat(exact[..., None].astype(bool), 4, axis=-1)],
            axis=-1,
        ),
    }


def report():
    gate = io.load(h.DEST, PINS[8335])
    z = io.load(text.DEST, PINS[8338])
    return {
        "run": 8344,
        "registration": REG,
        "sources": [PINS[n] for n in (8335, 8338)],
        "layout": "Gaps from the first unqueried display row only. One branch for each reply, two branches for each possible follow-up.",
    }, h.stack([freeze(gate, z, j) for j in range(2)])


if __name__ == "__main__":
    io.save(DEST, *report())

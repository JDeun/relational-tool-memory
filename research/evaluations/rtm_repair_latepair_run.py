"""R7187–88. Compare aligned and reversed late writes in two frozen models."""

import sys
from pathlib import Path

import rtm_repair_latepair_data as src
import rtm_repair_querybank_run as old
import torch
from rtm_repair_freshtrust_layer import LearnedMemory
from rtm_repair_querybank_layer import strengths

EXTRA = (5, 6, 7, 8) * 5 + (11, 5, 11, 5)
LAYOUT = old.LAYOUT + (
    " Stages 20:24 subtract e from u, 24:28 use d, 28:32 use d+ed, 32:36 use d-ed, "
    "36:40 use unscaled case agreement. 40:42 locally reverse then restore u+e, "
    "42:44 repeat for d+ed. Drop stores canonical d without the last four coefficients."
)


def without_cosine(gram, axis, beta):
    weights = torch.as_tensor(beta).clone()
    weights[-4:] = 0
    return LearnedMemory(gram, axis, weights)


def late(stage, u, agree, e, d):
    if stage < 20:
        return strengths(stage, u, agree, e)
    if stage >= 44:
        raise ValueError("Unknown late intervention")
    ed = agree * (1 - d.abs())
    if stage < 40:
        value = (u - e, d, d + ed, d - ed, agree)[(stage - 20) // 4]
    else:
        value = u + e if stage < 42 else d + ed
    return torch.zeros_like(u), value


def capture(net, tok, ids, data, device):
    return old.capture(
        net, tok, ids, data, device, extension=(EXTRA, without_cosine, late)
    )


def collect(name, path, root, out, device="cuda"):
    old.base.run(
        name,
        path,
        root,
        out,
        device,
        source=src,
        base=7186,
        capture_fn=capture,
        layout=LAYOUT,
    )


if __name__ == "__main__":
    collect(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

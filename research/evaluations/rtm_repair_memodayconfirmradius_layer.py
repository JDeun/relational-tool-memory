"""Measure ordinary and signed contrast reads for both training regimes."""

import numpy as np
import rtm_repair_memodayconfirmradius_data as m
import rtm_repair_memodaymatchedfit_data as fit
import torch
from rtm_repair_memodayhinge_geometry import decide
from rtm_repair_memodayhinge_layer import capture as collect


def both(block, gemma, x, z, head, bank, arm, s, active, mask):
    args = (block, gemma, x, z, head, bank, arm)
    selected = decide(*args, s, active, mask)
    if not active:
        return selected
    other = decide(*args, -s, active, mask)
    return torch.where(mask[:, 0], (selected - other) * 0.5, selected)


def capture(net, tok, gemma):
    options = {"panel": m.read(9716), "policy": m.read(9718), "second": both}
    old = collect(net, tok, gemma, **options)
    current = collect(net, tok, gemma, training=fit.read(9704 + int(gemma)), **options)
    for k, v in old.items():
        if k in (
            "x",
            "z",
            "prob",
            "lengths",
            "steps",
            "order",
            "odd_steps",
            "odd_order",
        ):
            np.testing.assert_array_equal(v, current[k])
        else:
            current["old_" + k] = v
    return current

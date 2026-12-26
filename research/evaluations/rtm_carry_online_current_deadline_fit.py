"""R2288–2289. Optimize a guaranteed review by opportunity four."""

import sys
from pathlib import Path
from unittest.mock import patch

import rtm_carry_online_current_anchor_fit as anchor
import torch

fit = anchor.run.fit
PATH = anchor.PATH.with_name("rtm-autoresearch-2289-deadline.npz")
WEIGHTS = PATH.with_name("rtm-autoresearch-2289-deadline-weights.npz")
TIME = PATH.with_suffix(".json")
OPTIONS = {**anchor.OPTIONS, "output": PATH, "weights_path": WEIGHTS}
SOURCE = "2384abc0453f9606df8b2388bd7c03e596c8e74ee34e5eb3a442bfe5bd91ce21"


def expected(z, r):
    if z.shape != r.shape or z.shape[-1] != 8:
        raise ValueError("expected eight opportunities")
    p = (2 * z[..., :3]).sigmoid()
    survival = torch.cat([torch.ones_like(p[..., :1]), 1 - p], -1).cumprod(-1)
    return (survival[..., :3] * p * r[..., :3]).sum(-1) + survival[..., 3] * r[..., 3]


def backward(z, r):
    value = r[..., 3]
    for j in (2, 1, 0):
        value = value + (2 * z[..., j]).sigmoid() * (r[..., j] - value)
    return value


if __name__ == "__main__":
    torch.set_num_threads(4)
    with patch.object(fit, "expected", expected):
        fit.main(Path(sys.argv[1]), SOURCE, timing=TIME, **OPTIONS)

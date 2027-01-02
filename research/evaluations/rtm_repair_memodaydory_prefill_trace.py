"""Matched endpoint traces through the first 43 blocks of a toy Dory."""

from unittest.mock import patch

import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from rtm_repair_memodaydory_row_model import PackedLast
from rtm_repair_memodaydory_slope_write import Writer


def _trace(cls, backend, cfg, weights, ids, loc):
    captures = []
    positions = core.positions(loc)

    class Traced(cls):
        def layer(self, x, j, cond=None):
            out = super().layer(x, j, cond)
            if j <= 42:
                if j != len(captures):
                    raise RuntimeError("Missing or repeated layer in prefill")
                captures.append(out[positions[:2]])
            return out

    net = Traced(cfg, weights, backend=backend)
    if cls is Dory:
        final = core.margin(net, net.finish(net.encode(ids), 1), positions)
    else:
        _, h, delta, _, _, final = net.recall(ids, loc, None, "base")
        if delta.any() or not torch.equal(h, captures[-1]):
            raise RuntimeError("Unexpected intervention during base replay")
    if len(captures) != 43 or final.shape != (8,):
        raise RuntimeError("Incomplete prefill trace")
    return torch.stack(captures).double(), final.double()


@torch.no_grad()
def collect(seed):
    """Store native FP32/64 measurements in FP64 and original heads in FP32.

    Order: dense recurrent, dense parallel, Writer, PackedLast, then dense
    recurrent and parallel in FP64 using exactly the same FP32 parameters.
    """
    cfg, w, ids, loc, heads = fixture(torch.float32, seed)
    promoted = {name: value.double() for name, value in w.items()}
    with patch.object(core, "YN", (1, 2)), torch.autocast("cpu", enabled=False):
        traces = [
            _trace(cls, backend, cfg, weights, ids, loc)
            for cls, backend, weights in (
                (Dory, recurrent, w),
                (Dory, parallel, w),
                (Writer, parallel, w),
                (PackedLast, parallel, w),
                (Dory, recurrent, promoted),
                (Dory, parallel, promoted),
            )
        ]
    endpoints, final = (torch.stack(rows) for rows in zip(*traces, strict=True))
    if endpoints.shape != (6, 43, 8, 8):
        raise RuntimeError("Unexpected endpoint dimensions")
    if not all(torch.isfinite(t).all() for t in (endpoints, final, *heads[:3])):
        raise ArithmeticError("Nonfinite synthetic trace")
    return {
        "endpoints": endpoints.numpy(),
        "final": final.numpy(),
        "relation": heads[0].numpy().copy(),
        "theta": heads[1].numpy().copy(),
        "vector": heads[2].numpy().copy(),
    }

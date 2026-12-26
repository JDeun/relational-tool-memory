"""Differentiable, single-token continuation of the eight-wide synthetic Dory."""

from functools import lru_cache

import torch
from rtm_repair_memodaydory_model import Dory, parallel, recurrent
from test_repair_memodaydory_suffix_model import readers
from torch.nn.attention import SDPBackend, sdpa_kernel


@lru_cache(maxsize=2)
def _fixture(serial):
    # The toy factory uses its own seeded CPU generator. Keep the two backends
    # separate and cache only frozen constants, never an input or a graph.
    # A first call inside inference_mode must still leave usable training weights.
    with (
        torch.random.fork_rng(devices=[]),
        torch.inference_mode(False),
        torch.no_grad(),
    ):
        source, _, _ = readers(torch.float64, end=6)
        net = Dory(source.c, source.w, backend=recurrent if serial else parallel)
        if net.end != 6 or len(net.c["layer_types"]) != 52 or net.c["hidden_size"] != 8:
            raise ValueError("Unexpected toy suffix configuration")
        return net, net.conditions(1)[0]


def forward(h, *, serial=False):
    """Map FP64 CPU states [N,8] after 42 to raw states [N,2,8] after 46 and 51.

    Each row is a single token with no preceding context. Both taps are before
    final RMS normalization. The serial route is a no-grad recurrent reference.
    """
    if (
        type(serial) is not bool
        or not isinstance(h, torch.Tensor)
        or h.layout != torch.strided
        or h.device.type != "cpu"
        or h.dtype != torch.float64
        or h.ndim != 2
        or not h.shape[0]
        or h.shape[1] != 8
        or not torch.isfinite(h).all()
    ):
        raise ValueError(
            "Expected a nonempty finite FP64 CPU matrix [N,8] and boolean serial"
        )
    net, condition = _fixture(serial)
    # Math SDP supports higher-order input derivatives on CPU. Keep the normal
    # dispatcher for the recurrent replay and restore caller settings on exit.
    with torch.no_grad() if serial else sdpa_kernel(SDPBackend.MATH):
        x = h[:, None, :]
        taps = []
        for j in range(43, 52):
            x = net.layer(x, j, condition)
            if j in (46, 51):
                taps.append(x[:, 0, :])
        out = torch.stack(taps, dim=1)
        if not torch.isfinite(out).all():
            raise ArithmeticError("Nonfinite toy suffix result")
        return out

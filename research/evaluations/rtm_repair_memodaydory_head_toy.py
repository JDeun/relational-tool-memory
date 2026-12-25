"""A synthetic 52-layer equivalence fixture. Never open a text or answer panel."""

from unittest.mock import patch

import numpy as np
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_head_model import Endpoint, Shared
from rtm_repair_memodaydory_slope_eval import ARMS, CAPTURES, route
from rtm_repair_memodaydory_slope_write import Writer

KIND = "lmlmlfmlmlmlfmlmlmlfmlmlmlfmlmlmlfmlmlmlmlfmlmlmlmlm"
SEEDS = (984501, 984502, 984503, 984504)


class CountEndpoint(Endpoint):
    def _read_last(self, x, cond):
        self.called.append(len(x))
        return super()._read_last(x, cond)


READERS = (Writer, Shared, CountEndpoint)
# Literal synthetic strings supply grouping flags only. Model inputs are random IDs.
RECORDS = [
    ("more than 1 s?", "fast 998 ms", "slow 998 ms"),
    ("more than 1 s?", "fast 990 ms", "fast 992 ms"),
    ("blue?", "blue 220 ms", "gray 330 ms"),
    ("blue?", "blue 220 ms", "blue 330 ms"),
]


def fixture(dtype, seed):
    from test_repair_memodaydory_compact import toy

    cfg, original, _ = toy(dtype)
    cfg.update(
        n_input_layers=14,
        n_recurrent_layers=24,
        n_output_layers=14,
        layer_types=[
            {"l": "linear_attention", "m": "mlp", "f": "full_attention"}[k]
            for k in KIND
        ],
    )
    # Use one toy weight template per kind and block. The time layout is the
    # actual checkpoint's, whereas width, head counts and parameters are synthetic.
    w = {k: v for k, v in original.items() if not k.startswith("model.layers.")}
    for j, kind in enumerate(KIND):
        index = (0 if j < 14 else 3 if j < 38 else 6) + "lfm".index(kind)
        prefix = f"model.layers.{index}."
        for k, v in original.items():
            if k.startswith(prefix):
                w[f"model.layers.{j}." + k[len(prefix) :]] = v
    rng = torch.Generator(device="cpu").manual_seed(seed)
    width = 16 + 4 * (seed % 4)
    ids = torch.randint(1, 32, (8, width), generator=rng)
    end = width - 1 - torch.tensor([0, 1, 3, 4, 2, 6, 5, 3])
    loc = torch.stack([end, end // 2, end // 2], dim=1)
    for i, j in enumerate((1, 4, 7, 3)):
        ids[2 * i + 1, :j] = ids[2 * i, :j]
    ids[torch.arange(width)[None, :] > end[:, None]] = 0

    def rand(n):
        return torch.randn(n, dtype=dtype, generator=rng)

    relation = rand(18) * 0.1
    relation[-1] = 0.5 if seed % 2 else -0.5
    theta = rand(9) * 0.24
    vector = rand(8)
    heads = (
        relation,
        theta,
        vector / vector.norm(),
        0.2 * rand(8),
        torch.tensor(0.125, dtype=dtype),
    )
    return cfg, w, ids, loc, heads


@torch.no_grad()
def trial(dtype, seed):
    cfg, w, ids, loc, heads = fixture(dtype, seed)
    results = {k: [] for k in CAPTURES}
    with patch.object(core, "YN", (1, 2)):
        for cls in READERS:
            net = cls(cfg, w, chunk=2)
            net.called = []
            rows = [
                route(net, ids, loc, j, heads, RECORDS, {}) for j in range(len(ARMS))
            ]
            if cls is CountEndpoint:
                kept = [8 - int((r["strong"] | r["sent"]).sum()) for r in rows]
                if net.called != [count for count in kept if count]:
                    raise RuntimeError("Endpoint bypass")
            for k, values in results.items():
                values.append(torch.stack([row[k] for row in rows]))
    return {k: torch.stack(v).numpy() for k, v in results.items()}


def sweep():
    arrays = {}
    for dtype in (torch.float32, torch.float64):
        samples = [trial(dtype, seed) for seed in SEEDS]
        for k in CAPTURES:
            arrays[f"{dtype}_{k}"] = np.stack([s[k] for s in samples])
    return arrays

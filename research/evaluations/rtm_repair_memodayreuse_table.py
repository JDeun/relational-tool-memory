"""Compile one notice into a direct column or an exhaustive day-pair table."""

import numpy as np
import rtm_repair_memodaykeys_layer as kv
import torch


@torch.no_grad()
def build(readers, rec, internal: bool):
    """Use only the marked notice and its opposite, with no order-specific data."""
    if not isinstance(internal, (bool, np.bool_)):
        raise TypeError("Expected a boolean reader selector")
    if not rec or any(v.ndim != 2 or v.shape[0] != 2 for v in rec.values()):
        raise ValueError("Expected one marked notice and one opposite notice")
    if not internal and readers.binary is None:
        z = (rec["final"][:1] - rec["final"][1:]).double() - readers.mu
        score = z @ readers.w
    else:
        z = rec["h"][:1] - rec["h"][1:] - readers.center
        x = z / kv.rms(z)
        if internal:
            memory = readers.memory[0]
            day = torch.arange(8, device=x.device)
            pairs = torch.stack(torch.meshgrid(day, day, indexing="ij"), dim=-1).view(
                64, 2
            )
            # One attention distribution and source projection serve all pairs.
            # The decoder requires one auxiliary state per changed residual.
            sub = {k: v[:1] for k, v in rec.items()}
            sub["aux"] = sub["aux"].expand(64, -1)
            logits = kv.response(
                readers.tail, sub, memory.keys(x), memory.values(pairs), "internal"
            )[0]
            return (
                logits.argmax(-1)
                .reshape(8, 8)
                .to(device="cpu", dtype=torch.uint8)
                .numpy()
            )
        score = readers.binary.score(x)
    # Both direct readers choose the first column at a zero margin.
    return (score < 0).reshape(1).to(device="cpu", dtype=torch.uint8).numpy()


def lookup(table, pairs):
    """Read current candidate days without retaining a reference to any order."""
    if (
        not isinstance(pairs, np.ndarray)
        or pairs.ndim != 2
        or pairs.shape[1] != 2
        or pairs.dtype != np.int64
        or (pairs.size and (pairs.min() < 0 or pairs.max() > 7))
    ):
        raise ValueError("Expected a batch of two day indices in 0 through 7")
    if not isinstance(table, np.ndarray) or table.dtype != np.uint8:
        raise ValueError("Expected a uint8 table")
    if table.shape == (1,) and table[0] <= 1:
        return pairs[:, table[0]].copy()
    if table.shape == (8, 8) and table.max() <= 7:
        return table[pairs[:, 0], pairs[:, 1]].astype(np.int64)
    raise ValueError("Expected a column selector or an eight-by-eight table of days")

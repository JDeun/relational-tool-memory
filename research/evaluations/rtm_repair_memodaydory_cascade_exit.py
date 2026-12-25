"""Endpoint decisions for a compacted batch of up to four global pairs."""

import torch


@torch.no_grad()
def decide(rows, scores, gate, *, adjust, final):
    """Return answer bits, exit flags, transfers and the own scores used.

    Local row positions may change between decisions. Partner membership
    and the signed gate always refer to the original eight rows.
    """
    if (
        type(adjust) is not bool
        or type(final) is not bool
        or any(
            not isinstance(t, torch.Tensor)
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or t.ndim != 1
            for t in (rows, scores, gate)
        )
        or rows.dtype != torch.long
        or scores.dtype not in (torch.float32, torch.float64)
        or scores.shape != rows.shape
        or gate.dtype != scores.dtype
        or gate.shape != (4,)
        or (rows < 0).any()
        or (rows >= 8).any()
        or (rows[1:] <= rows[:-1]).any()
        or not torch.isfinite(scores).all()
        or not torch.isfinite(gate).all()
        or (gate.abs() > 1).any()
    ):
        raise ValueError(
            "Expected sorted global row IDs, finite scores, four signed gates and boolean flags"
        )

    pending = torch.zeros(8, dtype=torch.bool, device=rows.device)
    pending[rows] = True
    active = gate != 0
    if ((pending[::2] ^ pending[1::2]) & active).any():
        raise ValueError("A singleton cannot retain a nonzero pair gate")
    table = scores.new_zeros(8)
    table[rows] = scores
    if adjust:
        # Skip zero gates entirely, including arithmetic that would round
        # away a small endpoint when reconstructing the original scores.
        selected = pending[::2] & active
        pairs = table.view(4, 2)
        values = pairs[selected]
        mean = values.mean(dim=1)
        contrast = (values[:, 0] - values[:, 1]) * 0.5
        moved = (1 + gate[selected]) * contrast
        pairs[selected] = torch.stack((mean + moved, mean - moved), dim=1)
        if not torch.isfinite(table).all():
            raise ValueError("Nonfinite adjusted scores")

    used = table[rows]
    own = used > 0
    if final:
        return own, torch.ones_like(own), torch.zeros_like(own), used

    # Only the original strong decisions at this stage can supply a peer.
    peer = rows ^ 1
    strong = table.abs() >= 0.25
    local_gate = gate[rows // 2]
    transferred = ~strong[rows] & pending[peer] & strong[peer] & (local_gate != 0)
    inferred = (table[peer] > 0) ^ (local_gate > 0)
    bits = torch.where(transferred, inferred, own)
    return bits, strong[rows] | transferred, transferred, used

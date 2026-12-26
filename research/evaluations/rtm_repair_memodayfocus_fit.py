"""Fit paired status readers with conflict cases occupying 48 of 64 pairs."""

import rtm_repair_memodaystatus_layer as layer
import torch
from torch import nn
from torch.nn import functional as F

_TRANSPOSE = (0, 2, 1, 3)


def _partners(swap):
    partner = torch.as_tensor(swap, device="cpu")
    ids = torch.arange(128, device="cpu")
    if (
        partner.shape != (128,)
        or partner.dtype != torch.int64
        or ((partner < 0) | (partner >= 128) | (partner == ids)).any()
        or not torch.equal(partner[partner], ids)
    ):
        raise ValueError("Expected 128 distinct reciprocal int64 partner indices")
    return partner


def batches(seed, swap):
    """Draw anchors with replacement and append each counterpart in the same order."""
    partner = _partners(swap)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    anchor = torch.randint(128, (384, 64), generator=generator, device="cpu")
    # The high bit is independent for every anchor. Invert the low bit for
    # the conflicts only, then exchange the two bits for the paired examples.
    code = 3 * torch.randint(2, (384, 64), generator=generator, device="cpu")
    code[:, :48] ^= 1
    transpose = torch.tensor(_TRANSPOSE, device="cpu")
    return (
        torch.cat((anchor, partner[anchor]), dim=1),
        torch.cat((code, transpose[code]), dim=1),
    )


def fit(tail, rec, targets, seed, mode, swap):
    """Train both views through a single binary loss on their mean logit."""
    h = rec["h"]
    partner = _partners(swap)
    targets = torch.as_tensor(targets, device=h.device)
    if (
        mode not in ("internal", "matched")
        or h.shape != (128, tail.width)
        or targets.shape != (128, 4)
        or targets.dtype == torch.bool
        or not ((targets == 1) | (targets == -1)).all()
        or not torch.equal(targets, targets[partner.to(h.device)][:, _TRANSPOSE])
    ):
        raise ValueError(
            "Expected signed labels invariant under partner and status exchange"
        )
    center = h.float().mean(0)
    signs = h.new_tensor(layer.GRID)
    torch.manual_seed(seed)
    w = nn.Parameter(torch.randn((2, tail.width), device=h.device) * 0.01)
    opt = torch.optim.AdamW([w], lr=0.004, weight_decay=0.01, foreach=False)
    ids, codes = (x.to(h.device) for x in batches(seed, partner))
    labels = (targets[ids[:, :64], codes[:, :64]] > 0).float()
    history = []
    with torch.enable_grad():
        for t, (i, s) in enumerate(zip(ids, codes, strict=True)):
            if t in (256, 352):
                opt.param_groups[0]["lr"] *= 0.35
            if mode == "internal":
                z = layer.intervene(tail, layer.pick(rec, i), w, signs[s])[0]
            else:
                z = layer.direct(h[i], center, w, signs[s])
            paired = (z[:64] + z[64:]) * 0.5
            loss = F.binary_cross_entropy_with_logits(paired, labels[t])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            history.append(loss.detach())
    return w.detach(), torch.stack(history)

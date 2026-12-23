"""Query-dependent correction along the frozen intermediate readout axis."""

import numpy as np
import torch
from rtm_repair_memodaythin_layer import depth
from rtm_repair_replica_general import GENERAL
from torch import nn


class Axis(nn.Module):
    """Store the center and signed half-difference of each reference pair."""

    def __init__(self, mid_head, refs):
        super().__init__()
        mid, gate = refs["mid"], refs["gate"]
        width = mid_head.mean.shape[-1]
        if (
            mid.shape != (64, 2, width)
            or gate.shape != (64,)
            or gate.dtype != torch.bool
        ):
            raise ValueError("Expected 64 positive/negative pairs with binary gates")
        for name in ("mean", "scale", "coef"):
            value = getattr(mid_head, name)
            if value.shape != (2, width) or value.dtype != torch.float32:
                raise ValueError("Expected a bilingual float32 reader")
            self.register_buffer(name, value.detach(), persistent=False)
        # Rows alternate English and Korean. Expand only the two language
        # dimensions, preserving the original ordering within each pair.
        z = (
            mid.detach().float().reshape(32, 2, 2, width) - self.mean[:, None]
        ) / self.scale[:, None]
        positive, negative = z.reshape(64, 2, width).unbind(1)
        self.register_buffer("center", (positive + negative) * 0.5, persistent=False)
        self.register_buffer("direction", (positive - negative) * 0.5, persistent=False)
        self.register_buffer("gate", gate.detach().clone(), persistent=False)

    def _evaluate(self, x, i, mode, *, force=False):
        if x.shape != self.mean.shape[1:] or not x.is_floating_point():
            raise ValueError("Expected one last-token residual vector")
        if not isinstance(i, (int, np.integer)) or not 0 <= i < 64:
            raise ValueError("Invalid policy index")
        if mode not in ("internal", "external", "erased", "swapped", "late", "plain"):
            raise ValueError("Unknown intervention mode")
        lang, slot = i % 2, i ^ 32 if mode == "swapped" else i
        w, scale = self.coef[lang], self.scale[lang]
        z = (x.float() - self.mean[lang]) / scale
        s = (z[None] @ w)[0]
        d = self.direction[slot]
        q = (torch.dot(z - self.center[slot], d) / (torch.dot(d, d) + 1e-6)).clamp(
            -1, 1
        )
        delta = 0.5 * (q - s)
        if not force:
            delta = delta * self.gate[slot]
        candidate = (x.float() + scale * (delta * w / (torch.dot(w, w) + 1e-12))).to(
            x.dtype
        )
        return (candidate if mode in ("internal", "swapped") else x), s, delta, q

    def forward(self, x, i, mode):
        return self._evaluate(x, i, mode)


def _forced_logits(net, block, ids, axis, slot):
    calls = []

    def edit(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if calls or h.ndim != 3 or h.shape[0] != 1 or not h.shape[1]:
            raise ValueError("Expected one middle-layer residual stream")
        calls.append(True)
        out = h.clone()
        out[0, -1] = axis._evaluate(h[0, -1], slot, "internal", force=True)[0]
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    with block.register_forward_pre_hook(edit, with_kwargs=True):
        result = net(input_ids=ids, use_cache=False, logits_to_keep=1)
    if not calls:
        raise ValueError("Missing middle-layer intervention")
    return result.logits[0, -1]


@torch.no_grad()
def general(net, tok, axis, device):
    """Compare full next-token distributions with a forced, unrelated memory."""
    block = net.model.language_model.layers[depth(net)[1]]
    rows = []
    for j, (question, _, _) in enumerate(GENERAL):
        tokens = tok(question, add_special_tokens=True).input_ids
        ids = torch.tensor([tokens], device=device)
        before = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        slot = 2 * (j % 12) + int(j < 12)
        forced = _forced_logits(net, block, ids, axis, slot)
        after = net(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1]
        a, b = before.double().log_softmax(-1), forced.double().log_softmax(-1)
        drift = (before.double() - after.double()).abs().max()
        kl = (a.exp() * (a - b)).sum()
        rows.append(torch.stack((drift, kl, a.argmax(), b.argmax())))
    result = torch.stack(rows).cpu().numpy()
    if not np.isfinite(result).all() or np.any(result[:, 1] < -1e-10):
        raise ValueError("Invalid language preservation measurements")
    result[:, 1] = np.maximum(result[:, 1], 0)
    return result

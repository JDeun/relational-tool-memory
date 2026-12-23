"""Write pair means into a residual memory. No address key enters the trust test."""

import rtm_repair_memodaythin_layer as layer
import torch
from torch import nn
from torch.nn.functional import cosine_similarity


class Bank(nn.Module):
    def __init__(self, pairs, refscore, head):
        super().__init__()
        if (
            pairs.ndim != 3
            or pairs.shape[:2] != (64, 2)
            or refscore.shape != (64, 2)
            or pairs.shape[2] != head.scale.shape[-1]
        ):
            raise ValueError("Expected two experiences per address")
        centers = pairs.mean(1)
        origin = centers.reshape(32, 2, -1).mean(0)
        self.register_buffer("origin", origin)
        self.register_buffer("slope", head.coef / head.scale)
        self.register_buffer("centers", torch.empty_like(centers))
        self.register_buffer("refs", torch.empty_like(refscore))

    def write(self, pairs, refscore, address):
        if (
            address.shape != (64,)
            or address.dtype != torch.long
            or not torch.equal(torch.sort(address).values, torch.arange(64))
            or torch.any(address % 2 != torch.arange(64) % 2)
        ):
            raise ValueError("Invalid same-language permutation")
        self.centers.copy_(pairs[address].mean(1))
        self.refs.copy_(refscore[address])

    def evaluate(self, x, slot):
        lang = slot % 2
        c = self.centers[slot] - self.origin[lang]
        sims = cosine_similarity(x - self.origin[lang], c, dim=-1)
        rel = self.refs[slot]
        gate = (sims >= 0.15) & (rel[:, 0] > rel[:, 1])
        shift = -0.5 * c
        return (
            x + shift,
            sims,
            gate,
            -0.5 * rel.mean(-1),
            (shift * self.slope[lang]).sum(-1),
        )

    def forward(self, x, i):
        out, _, gate, _, _ = self.evaluate(x[None], torch.tensor([i]))
        return torch.where(gate[0], out[0], x).to(x.dtype)


def advance(net, ids, slot, head, bank=None, kind=0):
    if kind not in range(3) or (bank is None and kind):
        raise ValueError("Unknown write")
    at = layer.depth(net)[2] - 1
    row = torch.arange(len(ids))
    col = torch.tensor([len(line) - 1 for line in ids])
    record = {}

    def edit(module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        if record or h.shape[:2] != (len(ids), max(map(len, ids))):
            raise ValueError("Unexpected pre-readout state")
        x = h[row, col].float()
        record["before"] = x
        if bank is None:
            return
        candidate, similarity, gate, late, projected = bank.evaluate(x, slot)
        record.update(sim=similarity, gate=gate, late=late, projected=projected)
        changed = torch.where(gate[:, None], candidate, x)
        selected = (x, changed, candidate)[kind]
        out = h.clone()
        out[row, col] = selected.to(h.dtype)
        if args:
            return (out, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": out}

    with net.model.language_model.layers[at].register_forward_pre_hook(
        edit, with_kwargs=True
    ):
        z, _, n = layer.early(net, ids, "cpu")
    lang = slot % 2
    score = (((z - head.mean[lang]) / head.scale[lang]) * head.coef[lang]).sum(-1)
    return record | {"score": score, "padded": torch.tensor(n)}

"""R7566. Project learned scores onto the simplex before editing the last MLP."""

import rtm_repair_memofeedback_layer as frozen
import torch
from rtm_repair_memolearn_layer import rms
from torch import nn
from torch.nn import functional as F

SEED = 756601
MODES = frozen.MODES
SIGNS = (0, 1, -1)


def sparse(scores):
    # The maximum prefix threshold is invariant to permutations, even at ties.
    if scores.ndim != 2 or scores.shape[1] != 3:
        raise ValueError("Expected three scores")
    top = scores.sort(1, descending=True).values
    thresholds = (top.cumsum(1) - 1) / scores.new_tensor([1, 2, 3])
    return (scores - thresholds.amax(1, keepdim=True)).clamp_min(0)


class Select(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(
            nn.Linear(18, 16), nn.Tanh(), nn.Linear(16, 1, bias=False)
        )
        nn.init.zeros_(self.score[-1].weight)

    def forward(self, z, sign):
        if z.shape[1:] != (3, 4) or sign not in SIGNS:
            raise ValueError("Expected three channels and an audit sign")
        joint, u, v = torch.tanh(32 * z).unbind(1)
        audit = joint.new_full((len(z), 1), float(sign))
        flag = torch.ones_like(audit)
        both = torch.cat(
            [
                joint.abs(),
                (u.abs() + v.abs()) / 2,
                u * v,
                joint * ((u + v) / 2),
                audit.abs(),
                flag,
            ],
            1,
        )

        def one(a, b, signal):
            return torch.cat([a.abs(), b.abs(), a * b, a * joint, signal, 0 * flag], 1)

        return sparse(
            self.score(
                torch.stack([both, one(u, v, audit), one(v, u, -audit)], 1)
            ).squeeze(-1)
        )


def triple(a, b, q):
    return torch.stack(
        [
            frozen.measure(a, b, q),
            frozen.measure(None, a, q),
            frozen.measure(None, b, q),
        ],
        1,
    )


def candidates(tail, rec, net, dist, mode):
    if mode not in MODES or dist.shape[1:3] != (3, 2):
        raise ValueError("Missing frozen reader")
    h = rec["h"]
    edits, signals = [], []
    for x in dist.unbind(1):
        epi, rel, z = net.components(h, x)
        if mode == "feedback":
            delta = (
                tail.replay(h + rms(h) * epi, rec["skip"], rec["aux"]) - rec["replayed"]
            )
        else:
            delta = epi
        edits.append(net.combine(epi, rel, delta)[0])
        signals.append(z)
    return torch.stack(edits, 1), torch.stack(signals, 1)


def blend(edits, weights):
    joint, one, two = (edits * weights[..., None]).unbind(1)
    return joint + (one + two)


def render(tail, rec, edit, mode):
    h, end = rec["h"], rec["replayed"]
    if mode == "direct":
        s = 32 * (edit * (1 + torch.tanh(h / rms(h)))).mean(1)
        return torch.stack([s, -s], 1)
    if mode == "external":
        return tail.project(end + rms(end) * edit)
    if mode not in ("feedback", "vector"):
        raise ValueError("Unexpected destination")
    return tail.project(tail.replay(h + rms(h) * edit, rec["skip"], rec["aux"]))


def fit(tail, rec, edits, z, mass, mode):
    if (
        len(z) != 1536
        or mass.shape != (3, 1536, 2)
        or edits.requires_grad
        or z.requires_grad
    ):
        raise ValueError("Expected frozen development states")
    torch.manual_seed(SEED)
    with torch.enable_grad():
        gate = Select().to(z.device)
        opt = torch.optim.AdamW(
            gate.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        neutral = tail.project(rec["replayed"])
        curve = []
        for n in range(90):
            slot = n % 3
            opt.zero_grad(set_to_none=True)
            w = gate(z, SIGNS[slot])
            logits = render(tail, rec, blend(edits, w), mode)
            if mode != "direct":
                logits = logits - neutral
            loss = -(F.log_softmax(logits, 1) * mass[slot]).sum() * 3
            loss.backward()
            opt.step()
            curve.append(loss.detach())
    trace = torch.stack(curve)
    if not torch.isfinite(trace).all():
        raise ValueError("Nonfinite objective")
    gate.eval().requires_grad_(False)
    # Average over the actual training distribution, not over unseen items.
    average = sum(
        (gate(z, v) * mass[k].sum(1, keepdim=True)).sum(0) for k, v in enumerate(SIGNS)
    )
    return gate, trace, average

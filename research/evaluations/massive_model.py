"""Put different versions of the last token through the same Qwen3 suffix.

A branch sees the unchanged prefix and itself. No branch can read another
branch, any padding, or the original last token. All use the same position.
"""

import hashlib

import rtm_qwen3_stream as qwen
import torch
from torch.nn import functional as F

BRANCHES = ("zero", "inside", "always", "reverse", "episode")


def unit(x):
    return F.normalize(x, dim=-1)


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Analogy:
    def __init__(self, description, experiences, indices):
        self.center = experiences.double().mean(0)
        self.desc = unit(description.double() - description.double().mean(0))
        self.keys = unit(experiences.double() - self.center)
        self.offsets = self.desc[indices] - self.keys
        self.labels = indices
        gram = self.keys @ self.keys.T
        self.fit = torch.linalg.solve(
            gram + 0.25 * torch.eye(len(gram), dtype=torch.double), self.offsets
        )

    def apply(self, items):
        v = items.double() - self.center
        q = unit(v)
        k = q @ self.keys.T
        near = k.argsort(dim=1, descending=True, stable=True)[:, :3]
        first = near[:, 0]
        match = self.labels[near]
        agree = (match.sort(dim=1).values.diff(dim=1) == 0).any(dim=1)
        strength = torch.where(
            k.amax(1) < 0.25, 0.0, torch.where(agree, 1.0, 0.5)
        ).double()
        delta = k @ self.fit
        effect = delta * strength[:, None]
        episode = self.offsets[first]
        choices = (torch.zeros_like(q), effect, delta, -effect, episode)
        writes = torch.stack(choices, 1) * v.norm(dim=1)[:, None, None]
        states = items[:, None] + writes.float()
        score = {
            "base": q @ self.desc.T,
            "scope": unit(q + effect) @ self.desc.T,
            "full": unit(q + delta) @ self.desc.T,
            "local": unit(q + episode) @ self.desc.T,
            "nearest": F.one_hot(self.labels[first], len(self.desc)).double(),
        }
        return (
            states,
            score,
            {
                "strength": strength.tolist(),
                "near": near.tolist(),
                "max_sim": k.amax(1).tolist(),
                "offset_norm": delta.norm(dim=1).tolist(),
                "written": digest(states),
                "fit": digest(self.fit),
            },
        )


def branching(ends, width, count):
    size = width + count
    slots = torch.arange(size)
    pos = slots[None].expand(len(ends), -1).clone()
    pos[:, width:] = ends[:, None]
    mask = (slots[:, None] >= slots[None, :]).expand(len(ends), -1, -1).clone()
    # The tail of each real prompt is replaced, not extended.
    mask[:, width:] = (slots[None, None, :] < ends[:, None, None]) | (
        slots[None, None, :] == slots[None, width:, None]
    )
    bias = torch.zeros_like(mask, dtype=torch.float32).masked_fill_(~mask, -torch.inf)
    return pos, bias[:, None]


def batches_at_split(parts, hidden):
    for which, ends, x in parts:
        hidden[which] = x[torch.arange(len(ends)), ends]


@torch.no_grad()
def run_model(network, descriptions, experiences, labels, requests, progress=None):
    cfg, tok, tensors = network
    texts = ["Topic: " + s + "\nAction:" for s in descriptions + experiences + requests]
    d, n, m = len(descriptions), len(experiences), len(requests)
    cut = d + n
    parts, lengths = qwen.prefix_batches(tok, tensors, texts, 8)
    rotary = qwen.Qwen3RotaryEmbedding(cfg)
    indices = torch.tensor(labels, dtype=torch.long)
    hidden = torch.zeros(len(texts), cfg.hidden_size)
    for i in range(28):
        layer = qwen.block(cfg, tensors, i)
        if i == 14:
            batches_at_split(parts, hidden)
            mid = Analogy(hidden[:d], hidden[d:cut], indices)
            states, early, details = mid.apply(hidden[cut:])
            for j, (which, ends, x) in enumerate(parts):
                source = torch.tensor(which) - cut
                # Dummy branches for anchors use an unchanged token, never a test vector.
                extra = (
                    x[torch.arange(len(ends)), ends][:, None]
                    .expand(-1, len(BRANCHES), -1)
                    .clone()
                )
                received = source >= 0
                extra[received] = states[source[received]]
                parts[j] = (which, ends, torch.cat([x, extra], 1))
        for j, (which, ends, x) in enumerate(parts):
            if i < 14:
                pos = torch.arange(x.size(1))[None]
                mask = None
            else:
                pos, mask = branching(ends, x.size(1) - len(BRANCHES), len(BRANCHES))
            parts[j] = (
                which,
                ends,
                layer(
                    x,
                    position_embeddings=rotary(x, pos),
                    attention_mask=mask,
                    position_ids=pos,
                    use_cache=False,
                ),
            )
        if progress and (i + 1) % 7 == 0:
            progress(i + 1)
    batches_at_split(parts, hidden)
    branches = torch.empty(m, len(BRANCHES), cfg.hidden_size)
    for which, _, x in parts:
        source = torch.tensor(which) - cut
        valid = source >= 0
        branches[source[valid]] = x[valid, -len(BRANCHES) :]
    last = Analogy(hidden[:d], hidden[d:cut], indices)
    _, late, final_meta = last.apply(hidden[cut:])
    scores = {"mid_" + k: v for k, v in early.items()} | {
        "late_" + k: v for k, v in late.items()
    }
    for j, key in enumerate(BRANCHES):
        scores[key] = unit(branches[:, j].double() - last.center) @ last.desc.T
    err = (scores["zero"] - scores["late_base"]).abs().max().item()
    assert err < 1e-4 and torch.equal(
        scores["zero"].argmax(1), scores["late_base"].argmax(1)
    )
    assert all(torch.isfinite(v).all() for v in scores.values())
    return {k: v.tolist() for k, v in scores.items()}, {
        "mid": details,
        "last": final_meta,
        "base_check": err,
        "lengths": lengths,
        "branches": digest(branches),
        "context": digest(hidden),
    }

"""Evaluate both retrieval rules without reading the query ID, phase or outcome."""

import torch
from torch.nn.functional import cosine_similarity


def grams(*lines):
    result = set()
    for text in lines:
        word = "".join(c for c in text.lower() if c.isalnum())
        result.update(word[i : i + 2] for i in range(len(word) - 1))
    return result


def dice(u, v):
    return 2 * len(u & v) / max(1, len(u) + len(v))


def decide(s, good, ids):
    best, ix = s.topk(2, dim=-1)
    i = ix[:, 0]
    allow = (
        (best[:, 0] >= 0.2)
        & (best[:, 0] - best[:, 1] >= 0.10)
        & good[torch.arange(len(i)), i]
    )
    return torch.where(allow, ids[torch.arange(len(i)), i], -1)


class Lookup:
    def __init__(self, obs, pairs, refs):
        self.origin = torch.from_numpy(obs["origin"])
        self.c = torch.cat((pairs, torch.from_numpy(obs["oldpairs"]))).mean(1)
        self.delta = -0.5 * (self.c - self.origin[torch.arange(128) % 2])
        allrefs = torch.cat((refs, torch.from_numpy(obs["oldrefs"])))
        self.valid = allrefs[:, 0] > allrefs[:, 1]
        self.words = [
            grams(q, *r)
            for a, b in (("memory", "refs"), ("oldmemory", "oldtext"))
            for q, r in zip(obs[a], obs[b], strict=True)
        ]

    def pick(self, x, slot, pool, queries):
        own = slot[:, None] == pool
        if not (own.sum(1) == 1).all() or (slot[:, None] % 2 != pool % 2).any():
            raise ValueError("Missing designated ID or language mismatch")
        bank = self.c[pool]
        good = self.valid[pool]
        mean = bank.mean(1, keepdim=True)
        anchor = cosine_similarity(x[:, None] - mean, bank - mean, dim=-1)
        lex = x.new_tensor(
            [
                [dice(u, self.words[j]) for j in row]
                for u, row in zip(queries, pool.tolist(), strict=True)
            ]
        )
        new = decide(anchor + 0.75 * lex + 0.05 * own, good, pool)
        lexical = decide(lex + 0.05 * own, good, pool)
        fixed = self.origin[slot % 2, None]
        sim = cosine_similarity(x[:, None] - fixed, bank - fixed, dim=-1)
        initial = sim[own]
        accept = (initial >= 0.15) & self.valid[slot]
        best, ix = sim.masked_fill(~good, -torch.inf).max(-1)
        fallback = pool.gather(1, ix[:, None]).flatten()
        previous = torch.where(
            accept,
            slot,
            torch.where((best >= 0.15) & (best - initial >= 0.10), fallback, -1),
        )
        return torch.stack([new, previous, lexical])

    def edit(self, x, ids):
        return torch.where((ids >= 0)[:, None], x + self.delta[ids.clamp_min(0)], x)

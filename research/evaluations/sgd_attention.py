"""One real Qwen3 attention intervention on token-to-role associations.

No tool utterances or labels are persisted. Schema probes see only the dialogue
through the current user turn and their own state. The primary comparison shares
the learned pointer and every score available to it, changing only attention.
"""

import hashlib
from dataclasses import dataclass

import rtm_qwen3_stream as qwen
import torch
from sgd_pointer import words
from sgd_source import clean
from torch.nn.functional import normalize

BRANCHES = ("full", "inside", "reverse", "local")


@dataclass
class Layout:
    tokens: list
    word_end: list
    intervals: list
    # Number of visible tokens and words at each USER boundary.
    turns: list


def layout(tok, d):
    tokens = []
    word_end = []
    intervals = []
    turns = []
    for who, text in d.turns:
        pre = "User: " if who == "USER" else "Assistant: "
        seq = tok(
            pre + text + "\n", add_special_tokens=False, return_offsets_mapping=True
        )
        offsets = seq["offset_mapping"]
        spans = words(text)
        intervals.append((text, spans, len(word_end)))
        for a, b in spans:
            j = max(
                i
                for i, (lo, hi) in enumerate(offsets)
                if lo < len(pre) + b and hi > len(pre) + a
            )
            word_end.append(len(tokens) + j)
        tokens.extend(seq["input_ids"])
        if who == "USER":
            turns.append((len(tokens), len(word_end)))
    assert tokens and word_end and turns
    assert word_end == sorted(set(word_end))
    return Layout(tokens, word_end, intervals, turns)


def pairs(plan, targets):
    links = set()
    for u, states in enumerate(targets):
        _, n = plan.turns[u]
        needed = {v for slot in states for v in slot}
        for text, spans, first in plan.intervals:
            if first >= n:
                break
            for j, (a, _) in enumerate(spans):
                for k in range(j, min(j + 5, len(spans))):
                    val = clean(text[a : spans[k][1]])
                    if val in needed:
                        for field, values in enumerate(states):
                            if val in values:
                                links.update(
                                    (first + t, field) for t in range(j, k + 1)
                                )
    return sorted(links)


def unit(x):
    return normalize(x, dim=-1)


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


class Memory:
    def __init__(self, bank, roles, plans, targets):
        self.mean = torch.cat(bank).mean(0)
        self.center = torch.cat(roles).mean(0)
        x = []
        y = []
        for z, s, p, t in zip(bank, roles, plans, targets, strict=True):
            bindings = pairs(p, t)
            if bindings:
                a, b = zip(*bindings, strict=True)
                x.append(z[list(a)])
                y.append(s[list(b)])
        self.x = unit(torch.cat(x) - self.mean)
        self.t = unit(torch.cat(y) - self.center)
        a = self.x.double()
        self.beta = torch.linalg.solve(
            a @ a.T + 0.25 * torch.eye(len(a), dtype=torch.double), self.t.double()
        ).float()

    def scores(self, z, s, plan):
        x = unit(z - self.mean)
        y = unit(s - self.center)
        direct = y @ x.T
        if len(s) == 1:
            contrast = direct
        else:
            vals, rows = direct.topk(2, dim=0)
            other = torch.where(
                torch.arange(len(s))[:, None] == rows[0], vals[1], vals[0]
            )
            contrast = direct - other
        affinity = x @ self.x.T
        relation = (y @ self.beta.T) @ affinity.T
        nearest = y @ self.t[affinity.argmax(1)].T
        base = torch.stack((direct, contrast, relation, nearest), 2)
        result = base.repeat(len(plan.turns), 1, 1)
        sizes = torch.tensor([w for _, w in plan.turns]).repeat_interleave(len(s))
        valid = torch.arange(len(z))[None, :] < sizes[:, None]
        return result * valid[:, :, None], valid


def standard(x, valid):
    norm = valid.sum(1, keepdim=True).clamp_min(1)
    centered = (x - (x * valid).sum(1, keepdim=True) / norm) * valid
    sigma = (centered.square().sum(1, keepdim=True) / norm).sqrt()
    return (centered / sigma.clamp_min(1e-6)).clamp(-3, 3), sigma


def masks(plan, count, features, valid):
    w = len(plan.tokens)
    ends = torch.tensor([n for n, _ in plan.turns]).repeat_interleave(count)
    positions = torch.cat((torch.arange(w), ends.repeat(len(BRANCHES))))
    ix = torch.arange(len(positions))
    allowed = ix[None, :] <= ix[:, None]
    allowed[w:] = (ix[None, :] < positions[w:, None]) | (ix[None, :] == ix[w:, None])
    bias = torch.zeros_like(allowed, dtype=torch.float32).masked_fill_(
        ~allowed, -torch.inf
    )
    rel = standard(features[:, :, 2], valid)[0]
    one = standard(features[:, :, 3], valid)[0]
    patch = torch.cat((torch.zeros_like(rel), rel, -rel, one))
    bias[w:, plan.word_end] += patch
    return positions[None], bias[None, None]


def prefix_data(tok, tensors, dialogues):
    plans = {}
    seqs = []
    refs = []
    slots = {}
    for d in dialogues:
        if d.turns not in plans:
            p = layout(tok, d)
            plans[d.turns] = (p, len(seqs))
            seqs.append(p.tokens)
        ref = []
        for f in d.fields:
            key = (f.name, f.description)
            if key not in slots:
                slots[key] = len(seqs)
                seqs.append(
                    tok.encode(
                        f.description + "\nField: " + f.name.replace("_", " "),
                        add_special_tokens=False,
                    )
                )
            ref.append(slots[key])
        refs.append((plans[d.turns], ref))
    # Look up only used embedding rows, dequantizing them once.
    vocab = torch.tensor([i for seq in seqs for i in seq])
    used, back = torch.unique(vocab, return_inverse=True)
    table = qwen.weight(tensors["token_embd.weight"], used.numpy())
    chunks = back.split([len(seq) for seq in seqs])
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    batches = []
    for i in range(0, len(order), 6):
        which = order[i : i + 6]
        ids = torch.nn.utils.rnn.pad_sequence(
            [chunks[t] for t in which], batch_first=True
        )
        batches.append((which, table[ids]))
    return batches, [len(seq) for seq in seqs], refs


def advance(layer, x, rotary, positions, bias=None):
    return layer(
        x,
        position_embeddings=rotary(x, positions),
        attention_mask=bias,
        position_ids=positions,
        use_cache=False,
    )


@torch.no_grad()
def encode(network, dialogues, training_labels, progress=None):
    cfg, tok, tensors = network
    rotary = qwen.Qwen3RotaryEmbedding(cfg)
    batches, lengths, refs = prefix_data(tok, tensors, dialogues)
    for i in range(23):
        layer = qwen.block(cfg, tensors, i)
        for j, (which, x) in enumerate(batches):
            pos = torch.arange(x.size(1))[None]
            batches[j] = (which, advance(layer, x, rotary, pos))
        if progress and i in (6, 13, 20, 22):
            progress(i + 1)
    h = {
        t: xx[: lengths[t]]
        for which, x in batches
        for t, xx in zip(which, x, strict=True)
    }
    n = len(training_labels)
    roles = [torch.stack([h[k][-1] for k in slots]) for _, slots in refs]
    plans = [p for (p, _), _ in refs]
    bank = [h[k][p.word_end] for (p, k), _ in refs]
    memory = Memory(bank[:n], roles[:n], plans[:n], training_labels)
    base = []
    valids = []
    branches = []
    for ((plan, k), _), s, z in zip(refs, roles, bank, strict=True):
        feats, valid = memory.scores(z, s, plan)
        base.append(feats)
        valids.append(valid)
        probes = s.repeat(len(BRANCHES) * len(plan.turns), 1)
        branches.append(torch.cat((h[k], probes))[None])
    del h, batches, bank
    for i in range(23, 28):
        layer = qwen.block(cfg, tensors, i)
        for j, x in enumerate(branches):
            pos, mask = masks(plans[j], len(roles[j]), base[j], valids[j])
            if i != 23:
                # Later blocks keep the same visibility but have no score bias.
                mask.masked_fill_(torch.isfinite(mask), 0)
            branches[j] = advance(layer, x, rotary, pos, mask)
        if progress and i in (23, 27):
            progress(i + 1)
    anchor = torch.cat(
        [x[0, p.word_end] for x, p in zip(branches[:n], plans[:n], strict=True)]
    ).mean(0)

    def probes(x, p):
        return x[0, len(p.tokens) :].reshape(len(BRANCHES), -1, x.shape[-1])

    center = torch.cat(
        [probes(x, p)[0] for x, p in zip(branches[:n], plans[:n], strict=True)]
    ).mean(0)
    outputs = {k: [] for k in (*BRANCHES, "external", "bare")}
    changes = []
    for x, p, f, valid in zip(branches, plans, base, valids, strict=True):
        tags = probes(x, p)
        delta = (tags[1] - tags[0]).norm(dim=1)
        changes.append([len(delta), int((delta > 1e-6).sum())])
        raw = (unit(tags - center) @ unit(x[0, p.word_end] - anchor).T) * valid
        for k, v in zip(BRANCHES, raw, strict=True):
            outputs[k].append(torch.cat([f, v[:, :, None]], dim=2).numpy())
        adj = standard(f[:, :, 2], valid)[0] * standard(raw[0], valid)[1]
        outputs["external"].append(
            torch.cat((f, (raw[0] + adj)[:, :, None]), dim=2).numpy()
        )
        bare = outputs["full"][-1].copy()
        bare[:, :, 2:4] = 0
        outputs["bare"].append(bare)
    proof = {
        "training_words": len(memory.x),
        "memory": digest(memory.beta),
        "branch_change": changes,
        "lengths": lengths,
        "features": {
            k: hashlib.sha256(b"".join(v.tobytes() for v in arr)).hexdigest()
            for k, arr in outputs.items()
        },
    }
    return outputs, proof

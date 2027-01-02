"""Layer-synchronous Qwen3 residual transfer, with a streamed full output head."""

import hashlib

import numpy as np
import rtm_qwen3_stream as stream
import torch
from rtm_bridge_prompts import LEVELS, TASKS, position


def signature(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def batches(model, groups):
    _, tok, tensors = model
    seq = []
    locations = []
    for group in groups:
        loc = {}
        for row in group:
            ids = tok.encode(row.text, add_special_tokens=False)
            assert 0 < len(ids) < 128 and all(0 <= k < 151643 for k in ids)
            site = position(tok, row.text, row.subject, ids) if row.layer else None
            loc[row.name] = (len(seq), site, len(ids))
            seq.append(ids)
        locations.append(loc)
    # All seven variants of the same question share one kernel and length.
    matched = [
        [loc[task][0]]
        + [
            loc[f"{task}.{m}{w}"][0]
            for m in ("early", "late", "restore")
            for w in range(2)
        ]
        for loc in locations
        for task in TASKS
    ]
    assigned = {i for group in matched for i in group}
    order = sorted(set(range(len(seq))) - assigned, key=lambda i: len(seq[i]))
    parts = []
    for selected in matched + [order[j : j + 8] for j in range(0, len(order), 8)]:
        ends = [len(seq[i]) - 1 for i in selected]
        ids = np.array([seq[i] + [0] * (max(ends) + 1 - len(seq[i])) for i in selected])
        x = stream.weight(tensors["token_embd.weight"], ids.ravel()).reshape(
            len(selected), ids.shape[1], -1
        )
        parts.append((selected, torch.tensor(ends), x))
    return parts, locations


def write(depth, states, group, loc, values):
    # Re-apply all four writes to a single slot, checking exact vector restoration.
    donors = [states[loc[f"donor{w}"][0]][-1].clone() for w in range(2)]
    by_observation = dict(zip(values[:2], donors, strict=True))
    traces = []
    snapshots = []
    for v in values:
        slot = by_observation[v].clone()
        snapshots.append(slot)
        traces.append(signature(slot))
    assert traces[:2] == traces[2:] and traces[0] != traces[1]
    for row in group:
        if row.layer == depth:
            i, site, _ = loc[row.name]
            states[i][site].copy_(snapshots[int(row.donor[-1])])
    return traces


def observer(after, selected, ends):
    def capture(module, inputs, out):
        after[selected] = out[0][torch.arange(len(selected)), ends]

    return capture


def execute(model, groups, observations):
    c, _, tensors = model
    parts, locations = batches(model, groups)
    dim = c.hidden_size
    answer = torch.empty(sum(map(len, groups)), dim)
    rotary = stream.Qwen3RotaryEmbedding(c)
    audits = [
        {
            "writes": {},
            "attention": {},
            "tokens": {k: v[2] for k, v in loc.items()},
            "sites": {k: v[1] for k, v in loc.items() if v[1] is not None},
        }
        for loc in locations
    ]
    for block in range(c.num_hidden_layers):
        layer = stream.block(c, tensors, block)
        states = {}
        if block in LEVELS.values():
            after = torch.empty_like(answer)

        for j, (selected, ends, x) in enumerate(parts):
            if block in LEVELS.values():
                handle = layer.self_attn.register_forward_hook(
                    observer(after, selected, ends)
                )
            pos = torch.arange(x.shape[1])[None]
            y = layer(
                x,
                position_embeddings=rotary(x, pos),
                attention_mask=None,
                position_ids=pos,
                use_cache=False,
            )
            if block in LEVELS.values():
                handle.remove()
            parts[j] = (selected, ends, y)
            if block + 1 in LEVELS.values():
                for k, i in enumerate(selected):
                    states[i] = y[k, : int(ends[k]) + 1]
            if block + 1 == c.num_hidden_layers:
                answer[selected] = y[torch.arange(len(selected)), ends]
        if block in LEVELS.values():
            mode = next(k for k, v in LEVELS.items() if v == block)
            for audit, loc in zip(audits, locations, strict=True):
                for task in TASKS:
                    a, b = [after[loc[f"{task}.{mode}{w}"][0]] for w in range(2)]
                    audit["attention"][f"{task}.{mode}"] = float(
                        torch.linalg.vector_norm(a - b)
                    )
        if block + 1 in LEVELS.values():
            for audit, g, loc, obs in zip(
                audits, groups, locations, observations, strict=True
            ):
                audit["writes"][str(block + 1)] = write(block + 1, states, g, loc, obs)
        del layer
    for audit, loc in zip(audits, locations, strict=True):
        audit["replayed"] = {}
        for task in TASKS:
            for w in range(2):
                a, b = [
                    answer[loc[f"{task}.{mode}{w}"][0]] for mode in ("early", "restore")
                ]
                audit["replayed"][task + str(w)] = [signature(a), signature(b)]
    del parts
    assert torch.isfinite(answer).all()
    return answer, locations, audits


def project(model, answer, locations, targets):
    # Labels enter only after every last-layer state has been computed.
    c, tok, tensors = model
    head = tensors["output.weight"]
    n = head.data.shape[0]
    norm = stream.weight(tensors["output_norm.weight"])
    assert n >= len(tok) and 0 < c.rms_norm_eps < 0.001
    z = torch.nn.functional.rms_norm(answer, (c.hidden_size,), norm, c.rms_norm_eps)
    names = []
    triples = []
    pairs = []
    for case, (loc, keys) in enumerate(zip(locations, targets, strict=True)):
        for task, tokens in zip(TASKS, keys, strict=True):
            for mode in ("base", "context", "early", "late", "output", "direct"):
                if mode == "direct" and task not in ("two", "natural"):
                    continue
                for w in range(1 if mode == "base" else 2):
                    names.append((case, task, mode))
                    pairs.append(tokens)
                    name = {
                        "base": task,
                        "output": task,
                        "direct": "direct" + str(w),
                    }.get(mode, f"{task}.{mode}{w}")
                    r = loc[name][0]
                    extras = (
                        (loc[f"donor{w}"][0], loc["unknown"][0])
                        if mode == "output"
                        else (0, 0)
                    )
                    triples.append((r, *extras))
    base, add, sub = torch.tensor(triples).T
    pair = torch.tensor(pairs)
    size = len(names)
    assert torch.all((0 <= pair) & (pair < n)) and torch.all(pair[:, 0] != pair[:, 1])
    vals = torch.full((size, 2), float("-inf"))
    best = torch.full((size,), float("-inf"))
    nxt = best.clone()
    arg = torch.zeros(size, dtype=torch.long)
    other = best.clone()
    for start in range(0, n, 2048):
        end = min(n, start + 2048)
        out = z @ stream.weight(head, np.arange(start, end)).T
        scores = out[base] + (out[add] - out[sub])
        v, i = scores.topk(2, dim=1)
        take = v[:, 0] > best
        nxt = torch.maximum(
            nxt, torch.where(take, torch.maximum(best, v[:, 1]), v[:, 0])
        )
        arg = torch.where(take, i[:, 0] + start, arg)
        best = torch.maximum(best, v[:, 0])
        ix, jx = torch.where((start <= pair) & (pair < end))
        col = pair[ix, jx] - start
        vals[ix, jx] = scores[ix, col]
        scores[ix, col] = float("-inf")
        other = torch.maximum(other, scores.amax(1))
    packed = torch.column_stack((vals, other, best, nxt))
    assert torch.isfinite(packed).all()
    reports = [{} for _ in locations]
    for (case, task, mode), values, token in zip(
        names, packed.tolist(), arg.tolist(), strict=True
    ):
        reports[case].setdefault(task, {}).setdefault(mode, []).append(values + [token])
    return reports

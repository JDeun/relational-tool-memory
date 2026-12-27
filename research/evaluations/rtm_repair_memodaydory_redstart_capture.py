"""REDSTART. Fit the key group on unedited training fields only.

The two diagnostics replace token IDs in place. Neither tokenization nor
the position of a finish token changes. History edits select saved source
branches and also rerun all branches on the first validation batch.
"""

from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import rtm_repair_memodaydory_dunnock_capture as prev
import torch
from rtm_repair_memodaydory_dowitcher_read import lexical3
from rtm_repair_memodaydory_model import Dory
from rtm_repair_memodaydory_pintail_capture import unknown
from rtm_repair_memodaydory_pochard_capture import means
from rtm_repair_memodaydory_skylark_capture import table_sequence

PATHS = ("small", "fold", "removed", "fixed", "value", "output", "group")
KERNEL_FLAGS = ("foldFeatures", "foldChoices", "commonIntact", "actualWrite")
FLAGS = {
    *KERNEL_FLAGS,
    "sameTokenBags",
    "otherStates",
    "changedStates",
    "restoredStates",
    "reappliedStates",
    "liveBaseline",
    "liveWriteChanged",
    "liveRestored",
    "liveReapplied",
    "groupFrozen",
}


class Tap(Dory):
    """Capture the normalized, scaled groups before the output projection."""

    def linear(self, name, x):
        if name == "model.layers.0.mixer.out_proj":
            self.groups = x
        return super().linear(name, x)


def select_group(fields, parts):
    """Pool command occurrences. Both endpoints use the same finish field."""
    y = torch.as_tensor(parts)
    if (
        fields.ndim != 4
        or fields.shape[1] != 3
        or y.shape != (len(fields), 4)
        or not ((y == 0) | (y == 1)).all()
    ):
        raise ValueError("Expected training A, B and two finish targets")
    x = torch.nn.functional.normalize(fields.double(), dim=-1)
    score = x.new_zeros(x.size(2))
    for f, bits in (
        (x[:, :2].flatten(0, 1), y[:, :2].flatten()),
        (x[:, 2], y[:, 2]),
        (x[:, 2], y[:, 3]),
    ):
        if not bits.any() or bits.all():
            raise ValueError("Missing class in training")
        delta = f[bits == 1].mean(0) - f[bits == 0].mean(0)
        score += delta.square().sum(-1)
    if not score.isfinite().all():
        raise ArithmeticError("Nonfinite group scores")
    return int(score.argmax())


def separators(tokenizer, prompts):
    """Keep the original last bar, including any whitespace in its token."""
    indices = []
    for text in prompts:
        bar = text.rindex("|")
        offsets = tokenizer.encode(text, add_special_tokens=False).offsets
        (j,) = [
            i
            for i, (a, b) in enumerate(offsets, 1)
            if a <= bar < b and text[a:b].strip() == "|"
        ]
        indices.append(j)
    return torch.tensor(indices)


def control_rows(ids, masks, lengths, seps, filler):
    """Return unique (ID sequence, finish indices) and two inverse maps."""
    position = ids.clone()
    columns = torch.arange(ids.size(1))
    position[(columns > 0) & (columns < seps[:, None])] = filler
    masked = ids.masked_fill(masks[:, :2].any(1), filler)
    if (
        (seps <= 0).any()
        or (seps >= lengths).any()
        or (masks[:, :2].any(1) & (columns >= seps[:, None])).any()
        or (masks[:, 2] & (columns <= seps[:, None])).any()
    ):
        raise ValueError("Misaligned final separator")
    keys = {}
    maps = []
    ends = [tuple(m.nonzero(as_tuple=True)[0].tolist()) for m in masks[:, 2]]
    for variant in (position, masked):
        index = []
        for row, size, end in zip(
            variant.tolist(), lengths.tolist(), ends, strict=True
        ):
            key = (tuple(row[:size]), end)
            index.append(keys.setdefault(key, len(keys)))
        maps.append(torch.tensor(index))
    return tuple(keys), maps


def endings(net, ids, masks, lengths, seps, filler):
    keys, maps = control_rows(ids, masks, lengths, seps, filler)
    emb = net.w["model.embed_tokens.weight"]
    out = emb.new_empty(len(keys), emb.size(1))
    order = sorted(range(len(keys)), key=lambda i: len(keys[i][0]))
    batch = 2 * d.BATCH
    for start in range(0, len(order), batch):
        ix = order[start : start + batch]
        tokens = torch.nn.utils.rnn.pad_sequence(
            [ids.new_tensor(keys[i][0]) for i in ix], batch_first=True
        )
        x = emb[tokens]
        for j in range(5):
            x = net.layer(x, j)
        for j, i in enumerate(ix):
            out[i] = x[j, list(keys[i][1])].mean(0)
    return out[maps[0]], out[maps[1]]


def original(tap, ids, mask, train):
    emb = tap.w["model.embed_tokens.weight"]
    weights = means(mask)
    x = emb[ids]
    states = [torch.bmm(weights, x)]
    training = None
    for j in range(5):
        x = tap.layer(x, j)
        if j == 0 and train:
            groups = tap.c["linear_num_key_heads"]
            training = torch.bmm(weights, tap.groups).unflatten(-1, (groups, -1))
        if j in (0, 2, 4):
            states.append(torch.bmm(weights, x))
    return torch.stack(states), training


def select(values, roles):
    rows = torch.arange(len(roles))[:, None]
    return tuple(values[name][rows, roles] for name in ("small", "group"))


def replay(kernel, net, ids, mask, group, branches, roles):
    results = []
    baseline = True
    for source in roles:
        fresh, _ = kernel(net, ids, mask, group)
        current = select(fresh, source)
        baseline &= d.matched(current, select(branches, source))
        results.append(current)
    old, new, undo, again = results
    return {
        "liveBaseline": bool(baseline),
        "liveWriteChanged": not d.same(old[0], new[0]),
        "liveRestored": d.matched(old, undo),
        "liveReapplied": d.matched(new, again),
    }


@torch.no_grad()
def panel(net, ids, masks, lengths, info, tables, parts, seps, filler, kernel):
    roles, independent = tables
    n = len(ids)
    train_count = prev.validate(
        ids, masks, lengths, info, np.ones(roles.shape[1:], dtype=np.bool_), roles
    )
    if train_count != len(parts):
        raise ValueError("Training labels must exclude all validation fields")
    emb = net.w["model.embed_tokens.weight"]
    if emb.dtype != torch.float32 or emb.device.type != "cpu":
        raise ValueError("Expected CPU FP32")
    tap = Tap(net.c, net.w, backend=net.gdp)
    fields = emb.new_empty(4, n, 3, emb.size(1))
    train_groups = []

    def batch(start):
        cut = slice(start, start + d.BATCH)
        size = int(lengths[cut].max())
        return cut, ids[cut, :size].contiguous(), masks[cut, :, :size]

    # No held-out forwards or labels enter the choice.
    for start in range(0, train_count, d.BATCH):
        cut, rows, mask = batch(start)
        fields[:, cut], groups = original(tap, rows, mask, True)
        train_groups.append(groups)
    selection = torch.cat(train_groups)
    chosen = select_group(selection, parts)
    paths = {}
    proof = dict.fromkeys(KERNEL_FLAGS, True)
    for start in range(0, n, d.BATCH):
        cut, rows, mask = batch(start)
        if start >= train_count:
            fields[:, cut], _ = original(tap, rows, mask, False)
        values, flags = kernel(net, rows, mask, chosen)
        if set(values) != set(PATHS) or set(flags) != set(KERNEL_FLAGS):
            raise ValueError("Unexpected kernel outputs")
        for key in KERNEL_FLAGS:
            proof[key] &= bool(flags[key])
        for key, v in values.items():
            if v.ndim != 4 or v.shape[:3] != (len(rows), 2, 3):
                raise ValueError("Expected physical branches for three fields")
            if key not in paths:
                paths[key] = v.new_empty(n, *v.shape[1:])
            paths[key][cut] = v
        if start == train_count:
            proof.update(
                replay(kernel, net, rows, mask, chosen, values, roles[:, : len(rows)])
            )
        if start + d.BATCH < n:
            print("completed prefix", start // d.BATCH, flush=True)
    held = {k: v[train_count:] for k, v in paths.items()}
    prior, new, undo, again = (select(held, s) for s in roles)
    proof.update(
        otherStates=bool(independent),
        changedStates=not d.same(prior[0], new[0]),
        restoredStates=d.matched(prior, undo),
        reappliedStates=d.matched(new, again),
        groupFrozen=chosen == select_group(selection, parts),
    )
    nonzero = (held["small"] != held["removed"]).flatten(2).any(-1)
    solo, _, _ = prev.isolated(net, ids, masks)
    position, masked = endings(net, ids, masks, lengths, seps, filler)
    tensors = dict(
        paths,
        fields=fields,
        isolated=solo,
        position=position,
        masked=masked,
        lengths=lengths,
        roles=roles,
        nonzero=nonzero,
    )
    if not all(v.isfinite().all() for v in tensors.values()):
        raise ArithmeticError("Nonfinite capture")
    cache = {k: v.numpy() for k, v in tensors.items()}
    cache["info"] = info
    print("completed prefix", (n - 1) // d.BATCH, flush=True)
    return cache, proof


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_gudgeon_policy import memory
    from rtm_repair_memodaydory_redstart_device import verify_bags
    from rtm_repair_memodaydory_redstart_kernel import paths
    from tokenizers import Tokenizer

    ht, hv = histories
    if len(prompts) != 1280 or len(ht["tools"]) != 256 or len(hv["tools"]) != 1024:
        raise ValueError("Unexpected batch count")
    torch.set_num_threads(6)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    if net.w["model.embed_tokens.weight"].size(1) != 3072:
        raise ValueError("Expected Dory width 3072")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids, masks, cost = d.tokens(tokenizer, prompts)
    info = np.concatenate((memory(ht), memory(hv)), axis=0)
    same = verify_bags(tokenizer, prompts)
    # Use the period token itself, excluding any implicit leading space.
    filler = tokenizer.encode(".", add_special_tokens=False).ids[-1]
    cache, proof = panel(
        net,
        ids,
        masks,
        cost[:, 0],
        info,
        table_sequence(hv),
        train["parts"],
        separators(tokenizer, prompts),
        filler,
        paths,
    )
    cache["tri"] = lexical3(prompts)
    cache["unknown"] = unknown(prompts, len(ht["tools"]))
    proof["sameTokenBags"] = bool(same)
    if set(proof) != FLAGS or not all(type(v) is bool for v in proof.values()):
        raise ValueError("Unexpected REDSTART capture proof")
    return cache, proof

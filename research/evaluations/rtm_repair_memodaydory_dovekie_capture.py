"""DOVEKIE. Pool unedited contextual fields and write the selected two rows.

The field order in memory is A, B, ending. The prefix retains the actual
surface order, all context, BOS and separators. No task label is inspected.
"""

from pathlib import Path

import numpy as np
import torch

LEVELS = ("emb", "l0", "l2", "l4")
BATCH = 8


def spans(text):
    """Character intervals excluding the source marker and outside whitespace."""
    if not isinstance(text, str) or text.count("|") != 3:
        raise ValueError("expected four text fields")
    parts = text.split(" | ")
    if len(parts) != 4 or not all(p.strip() for p in parts):
        raise ValueError("expected nonempty fields separated by space-bar-space")
    intervals = [None] * 3
    start = 0
    for i, part in enumerate(parts):
        left = start + len(part) - len(part.lstrip())
        right = start + len(part.rstrip())
        if i in (1, 2):
            if text[left] not in ("A", "B"):
                raise ValueError("missing A/B field marker")
            index = int(text[left] == "B")
            if intervals[index] is not None:
                raise ValueError("duplicate field marker")
            left += 1
            while left < right and text[left].isspace():
                left += 1
            if left >= right:
                raise ValueError("empty command")
            intervals[index] = (left, right)
        elif i == 3:
            intervals[2] = (left, right)
        start += len(part) + 3
    return tuple(intervals)


def tokens(tokenizer, prompts):
    rows, selected = [], []
    for text in prompts:
        intervals = spans(text)
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if not encoded.ids or len(encoded.ids) != len(encoded.offsets):
            raise ValueError("missing token offsets")
        rows.append(torch.tensor([1, *encoded.ids], dtype=torch.long))
        belongs = torch.zeros((len(rows[-1]), 3), dtype=torch.bool)
        for j, (a, b) in enumerate(encoded.offsets, 1):
            if not 0 <= a <= b <= len(text):
                raise ValueError("expected character offsets")
            piece = text[a:b]
            if not piece.strip():
                continue
            # Whitespace attached to a token is not a field boundary. Exclude
            # tokens containing a marker or delimiter as well as pure whitespace.
            first = a + len(piece) - len(piece.lstrip())
            end = a + len(piece.rstrip())
            for index, (left, right) in enumerate(intervals):
                if left <= first and end <= right:
                    belongs[j, index] = True
        if not belongs.any(0).all():
            raise ValueError("no nonempty token within a field")
        selected.append(belongs)
    ids = torch.nn.utils.rnn.pad_sequence(rows, batch_first=True)
    masks = (
        torch.nn.utils.rnn.pad_sequence(selected, batch_first=True)
        .transpose(1, 2)
        .contiguous()
    )
    lengths = torch.tensor([len(row) for row in rows])
    cost = torch.stack((lengths, torch.full_like(lengths, ids.size(1))), 1)
    return ids, masks, cost


@torch.no_grad()
def summarize(net, ids, masks):
    """Stream complete prefixes in eight-row batches, retaining three means."""
    from rtm_repair_memodaydory_gudgeon_read import _prefix

    emb = net.w["model.embed_tokens.weight"]
    if emb.device.type != "cpu" or emb.dtype != torch.float32:
        raise ValueError("expected CPU FP32")
    if masks.shape != (len(ids), 3, ids.size(1)) or masks[:, :, 0].any():
        raise ValueError("invalid field masks")
    weights = masks.float() / masks.sum(2, keepdim=True)
    result = emb.new_empty(len(LEVELS), len(ids), 3, emb.size(1))
    scratch = emb.new_empty(len(LEVELS), BATCH, ids.size(1), emb.size(1))
    for start in range(0, len(ids), BATCH):
        rows = slice(start, start + BATCH)
        batch = ids[rows]
        dest = scratch[:, : len(batch)]
        _prefix(net, batch, dest)
        for j, hidden in enumerate(dest):
            torch.bmm(weights[rows], hidden, out=result[j, rows])
        print("completed prefix", start // BATCH, flush=True)
    if not torch.isfinite(result).all():
        raise ArithmeticError("nonfinite field means")
    return result


def select(fields, role=None):
    if fields.ndim != 3 or fields.size(1) != 3:
        raise ValueError("expected A, B and ending")
    if role is None:
        first = fields[:, :2].mean(1)
    else:
        if (
            role.shape != (len(fields),)
            or role.dtype != torch.long
            or not ((role == 0) | (role == 1)).all()
        ):
            raise ValueError("expected one binary role per request")
        first = fields[torch.arange(len(fields)), role]
    return torch.stack((first, fields[:, 2]), 1)


@torch.no_grad()
def run(net, slots):
    """No cross-request state. The MLP output is also a matched comparison."""
    first, second = torch.empty_like(slots), torch.empty_like(slots)
    for start in range(0, len(slots), BATCH):
        rows = slice(start, start + BATCH)
        first[rows] = net.layer(slots[rows], 1)
        second[rows] = net.layer(first[rows], 2)
    if not (torch.isfinite(first).all() and torch.isfinite(second).all()):
        raise ArithmeticError("nonfinite suffix")
    return first, second


def same(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(
            a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
        )
    )


def matched(a, b):
    return all(same(x, y) for x, y in zip(a, b, strict=True))


@torch.no_grad()
def panel(net, fields, info, mask, revisions):
    """Build paired arms. Independent runs for opposite and corrected roles.

    Only role-independent computations on the unmodified source fields
    are shared. No arm uses the predictions or selected states of a peer.
    """
    if fields.ndim != 4 or fields.shape[0] != 4 or fields.shape[2] != 3:
        raise ValueError("invalid original summaries")
    total = fields.size(1)
    if (
        info.shape != (total, 2, 15)
        or info.dtype != np.int64
        or not np.all(info[:, :, 0].sum(1) == 1)
    ):
        raise ValueError("expected opposite roles")
    n = total - len(mask)
    if (
        not 0 < n < total
        or mask.shape != (total - n, 2)
        or mask.dtype != np.bool_
        or mask[:, 1].any()
        or not mask[:, 0].any()
    ):
        raise ValueError("expected an edit in held-out mode zero")
    roles = torch.from_numpy(info[:, :, 0])
    states = {
        name: torch.stack([select(level, r) for r in roles.T], 1)
        for name, level in zip(LEVELS, fields, strict=True)
    }
    selected = [run(net, states["l0"][:, m]) for m in range(2)]
    states["mlp"], states["internal"] = [
        torch.stack(pair, 1) for pair in zip(*selected, strict=True)
    ]
    base = fields[1]
    # The three-row and role-free paths depend only on the shared prefix.
    full = run(net, base)[1]
    states["late"] = torch.stack([select(full, r) for r in roles.T], 1)
    states["plain"] = select(full)[:, None].expand(-1, 2, -1, -1).contiguous()
    neutral = select(base)
    states["removed"] = run(net, neutral)[1][:, None].expand(-1, 2, -1, -1).contiguous()
    states["opposite"] = torch.stack(
        [run(net, select(base, 1 - r))[1] for r in roles.T], 1
    )

    before = states["internal"][n:]
    rows = torch.from_numpy(mask[:, 0])
    target = torch.from_numpy(mask)
    prior = info[n:]
    live = []
    for key, table, changed in zip(
        (None, "editNew", "editUndo", "editAgain"),
        revisions,
        (False, True, False, True),
        strict=True,
    ):
        if (
            table.shape != prior.shape
            or table.dtype != prior.dtype
            or not np.array_equal(table[:, :, 1:], prior[:, :, 1:])
        ):
            raise ValueError("edit changed unrelated calibration")
        diff = table[:, :, 0] != prior[:, :, 0]
        if not np.array_equal(diff, mask if changed else np.zeros_like(mask)):
            raise ValueError("edit scope mismatch")
        role = torch.from_numpy(table[:, 0, 0])[rows]
        written = select(base[n:][rows], role)
        mlp, output = run(net, written)
        live.append((written, mlp, output))
        if key is not None:
            rebuilt = before.clone()
            rebuilt[target] = output
            states[key] = rebuilt
    initial, new, undo, again = live
    reference = tuple(states[k][n:][target] for k in ("l0", "mlp", "internal"))
    proof = {
        "otherStates": all(
            same(before[~target], states[k][~target])
            for k in ("editNew", "editUndo", "editAgain")
        ),
        "changedStates": not same(before[target], states["editNew"][target]),
        "restoredStates": same(before, states["editUndo"]),
        "reappliedStates": same(states["editNew"], states["editAgain"]),
        "liveBaseline": matched(initial, reference),
        "commonIntact": all(
            same(written[:, 1], base[n:][rows, 2]) for written, _, _ in live
        ),
        "actualWrite": not same(states["l0"][:, 0], neutral)
        and not same(states["l0"][:, 1], neutral),
        "liveWriteChanged": not same(initial[0], new[0]),
        "liveStateChanged": not same(initial[-1], new[-1]),
        "liveRestored": matched(initial, undo),
        "liveReapplied": matched(new, again),
    }
    cache = {k: v.numpy() for k, v in states.items()}
    cache.update(fields=fields.numpy(), info=info, edited=mask)
    return cache, proof


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    """512 prompts in training/held-out order. No labels enter extraction."""
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_gudgeon_policy import memory, revise
    from tokenizers import Tokenizer

    del train
    ht, hv = histories
    if len(prompts) != 512 or any(len(t["tools"]) != 256 for t in (ht, hv)):
        raise ValueError("unexpected panel")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    if net.w["model.embed_tokens.weight"].size(1) != 3072:
        raise ValueError("expected 3072 features")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids, masks, cost = tokens(tokenizer, prompts)
    fields = summarize(net, ids, masks)
    info = np.concatenate([memory(ht), memory(hv)], 0)
    mask = (np.asarray(hv["tools"])[:, None] == 0) & (np.arange(2) == 0)
    if mask.sum() != 32:
        raise ValueError("unexpected revision count")
    revisions = (
        memory(revise(hv) if edited else hv) for edited in (False, True, False, True)
    )
    cache, proof = panel(net, fields, info, mask, revisions)
    cache.update(cost=cost.numpy(), fieldMask=masks.numpy())
    return cache, proof

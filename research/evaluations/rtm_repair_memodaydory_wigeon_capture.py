"""WIGEON. Inject a signed embedding contrast into the ending before layer 0.

Keep every token and the full, ordered context. Both signs are evaluated
for audit. The source is selected later using the evidence available to a
single request. No training label or current device signal enters capture.
"""

from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch
from rtm_repair_memodaydory_pochard_capture import (
    COST_COLUMNS,
    FLAGS,
    edit_roles,
    means,
    table_sequence,
    write,
)


def pass_layers(net, states, weights):
    """Ending means after the actual write, layer 0 and then layer 1."""
    native = net.layer(states, 0)
    mlp = net.layer(native, 1)
    if not torch.isfinite(native).all() or not torch.isfinite(mlp).all():
        raise ArithmeticError("nonfinite token path")
    return tuple(torch.bmm(weights[:, 2:3], x)[:, 0] for x in (states, native, mlp))


def verify_batch(net, embedding, end, weights, fields, paths, affected, roles):
    """Rebuild the four selected paths at the original batch/sequence shape.

    Only the edited tool contributes new records. The rest of each replay
    batch is unmodified context, preserving the matrix multiplication shape.
    """
    common, exact, baseline = True, True, True
    runs = []
    for source in roles:
        selection = torch.zeros(len(embedding), dtype=torch.long)
        selection[affected] = source
        mark = torch.zeros_like(end)
        mark[affected] = end[affected]
        states = write(embedding, mark, fields, selection)
        common &= d.same(states[~mark], embedding[~mark])
        for row, r in zip(affected.tolist(), source.tolist(), strict=True):
            contrast = (fields[row, 0] - fields[row, 1]) / 2
            expected = embedding[row, end[row]] + (-contrast if r else contrast)
            exact &= d.same(states[row, end[row]], expected)
        out = tuple(x[affected] for x in pass_layers(net, states, weights))
        baseline &= d.matched(out, [x[affected, source] for x in paths])
        runs.append((states[mark], *out))
    old, changed, undo, again = runs
    return torch.stack([item[2] for item in runs]), {
        "liveBaseline": baseline,
        "commonIntact": common,
        "actualWrite": exact,
        "liveWriteChanged": not d.same(old[0], changed[0]),
        "liveStateChanged": not d.same(old[2], changed[2]),
        "liveRestored": d.matched(old, undo),
        "liveReapplied": d.matched(changed, again),
    }


@torch.no_grad()
def panel(net, ids, masks, lengths, info, edited, tables):
    from rtm_repair_memodaydory_gudgeon_read import _prefix

    n = len(ids)
    start_test = n - len(edited)
    if (
        info.shape != (n, 2, 15)
        or info.dtype != np.int64
        or not np.isin(info[:, :, 0], (0, 1)).all()
        or not np.all(info[:, :, 0].sum(1) == 1)
    ):
        raise ValueError("expected opposite roles and two calibrated memories")
    if (
        not 0 < start_test < n
        or masks.shape != (n, 3, ids.size(1))
        or masks.dtype != torch.bool
        or masks[:, :, 0].any()
        or (masks.sum(1) > 1).any()
        or lengths.shape != (n,)
        or (lengths > ids.size(1)).any()
        or (lengths <= 1).any()
    ):
        raise ValueError("invalid split or token dimensions")
    if (masks.any(1) & (torch.arange(ids.size(1))[None] >= lengths[:, None])).any():
        raise ValueError("padding enters field")
    emb = net.w["model.embed_tokens.weight"]
    if emb.dtype != torch.float32 or emb.device.type != "cpu":
        raise ValueError("expected CPU FP32")
    hidden = emb.size(1)
    edits = edit_roles(info[start_test:], edited, tables)
    targets = torch.from_numpy(edited)
    affected_all = torch.zeros(n, dtype=torch.bool)
    affected_all[start_test:] = targets[:, 0]
    fields = emb.new_empty(4, n, 3, hidden)
    native = emb.new_empty(n, 2, hidden)
    mlp = torch.empty_like(native)
    written = torch.empty_like(native)
    cost = torch.empty(n, len(COST_COLUMNS), dtype=torch.long)
    nonzero = torch.empty(n, dtype=torch.bool)
    live = emb.new_empty(4, int(affected_all.sum()), hidden)
    seen = 0
    proofs = []
    for offset in range(0, n, d.BATCH):
        cut = slice(offset, offset + d.BATCH)
        width = int(lengths[cut].max())
        batch = ids[cut, :width].contiguous()
        mask = masks[cut, :, :width]
        raw = emb.new_empty(4, len(batch), width, hidden)
        _prefix(net, batch, raw)
        w = means(mask)
        for j, level in enumerate(raw):
            torch.bmm(w, level, out=fields[j, cut])
        # All branches have the same padded width and original token count.
        cost[cut, ::2] = lengths[cut, None]
        cost[cut, 1::2] = width
        embedding, end, summaries = raw[0], mask[:, 2], fields[0, cut]
        paths = written[cut], native[cut], mlp[cut]
        for role in (0, 1):
            source = torch.full((len(batch),), role, dtype=torch.long)
            states = write(embedding, end, summaries, source)
            if not d.same(states[~end], embedding[~end]):
                raise ArithmeticError("write altered non-ending positions")
            # Count actual token changes, before the mean or any model layer.
            # A rounded-away displacement must not count as an active write.
            changed = (states != embedding).any(dim=(1, 2))
            if role == 0:
                nonzero[cut] = changed
            else:
                nonzero[cut] &= changed
            for path, result in zip(paths, pass_layers(net, states, w), strict=True):
                path[:, role] = result
        affected = affected_all[cut].nonzero(as_tuple=True)[0]
        if len(affected):
            roles = edits[:, affected + offset - start_test]
            runs, proof = verify_batch(
                net, embedding, end, w, summaries, paths, affected, roles
            )
            live[:, seen : seen + len(affected)] = runs
            proofs.append(proof)
            seen += len(affected)
        print("completed prefix", offset // d.BATCH, flush=True)
    if seen != live.size(1) or not all(
        torch.isfinite(v).all() for v in (fields, native, mlp, written, live)
    ):
        raise ArithmeticError("incomplete/nonfinite capture")
    roles = torch.from_numpy(info[start_test:, :, 0])
    before = native[start_test:][torch.arange(len(edited))[:, None], roles]
    records = {}
    for name, value in zip(("editNew", "editUndo", "editAgain"), live[1:], strict=True):
        state = before.clone()
        state[targets] = value
        records[name] = state
    flags = {
        k: (any if k in ("liveWriteChanged", "liveStateChanged") else all)(
            row[k] for row in proofs
        )
        for k in proofs[0]
    }
    flags.update(
        otherStates=all(
            d.same(before[~targets], v[~targets]) for v in records.values()
        ),
        changedStates=not d.same(before[targets], records["editNew"][targets]),
        restoredStates=d.same(before, records["editUndo"]),
        reappliedStates=d.same(records["editNew"], records["editAgain"]),
    )
    if set(flags) != FLAGS or not all(type(v) is bool for v in flags.values()):
        raise ValueError("unexpected state proof")
    cache = {name: v.numpy() for name, v in records.items()}
    cache.update(
        fields=fields.numpy(),
        nonzero=nonzero[start_test:].numpy().copy(),
        native=native.numpy(),
        mlp=mlp.numpy(),
        written=written.numpy(),
        cost=cost.numpy(),
        fieldMask=masks.numpy(),
        edited=edited,
        info=info,
    )
    return cache, flags


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_gudgeon_policy import memory
    from tokenizers import Tokenizer

    del train
    ht, hv = histories
    if len(prompts) != 768 or len(ht["tools"]) != 256 or len(hv["tools"]) != 512:
        raise ValueError("unexpected batch count")
    torch.set_num_threads(4)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = Path(checkpoint)
    net = load_native(checkpoint, prefill=True)
    if net.w["model.embed_tokens.weight"].size(1) != 3072:
        raise ValueError("expected Dory width 3072")
    tokenizer = Tokenizer.from_file(str(checkpoint / "tokenizer.json"))
    ids, masks, cost = d.tokens(tokenizer, prompts)
    info = np.concatenate((memory(ht), memory(hv)), axis=0)
    edited = (np.asarray(hv["tools"])[:, None] == 0) & (np.arange(2) == 0)
    if edited.sum() != 64:
        raise ValueError("unexpected edit count")
    return panel(net, ids, masks, cost[:, 0], info, edited, table_sequence(hv))

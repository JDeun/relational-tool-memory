"""GOLDENEYE. Condition the last command token on its first at layer zero.

Both physical sources are evaluated for audit. A single request sees only
its own selected path. No current device signal or label enters capture.
The first and last positions coincide for single-token commands.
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
)


def gate(first):
    rms = (first.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    return 1 + 0.5 * torch.tanh(first / rms)


def boundaries(masks):
    """Return the first and last offsets in each A/B field, in physical order."""
    commands = masks[:, :2]
    if masks.dtype != torch.bool or not commands.any(-1).all():
        raise ValueError("missing command")
    positions = torch.arange(masks.size(-1))
    first = torch.where(commands, positions, masks.size(-1)).amin(-1)
    last = torch.where(commands, positions, -1).amax(-1)
    return torch.stack((first, last), dim=-1)


def write(h0, edges, source, rows=None):
    """Use the unmodified first state even if it is also the target token."""
    if rows is None:
        rows = torch.arange(len(h0))
    if (
        source.shape != (len(rows),)
        or source.dtype != torch.long
        or not ((source == 0) | (source == 1)).all()
        or edges.shape != (len(h0), 2, 2)
        or edges.dtype != torch.long
    ):
        raise ValueError("invalid source or command boundaries")
    first, last = edges[rows, source].unbind(-1)
    states = h0.clone()
    states[rows, last] = h0[rows, last] * gate(h0[rows, first])
    return states


def pass_layers(net, states, weights, last):
    """Read the selected command token and original ending mask at each depth."""
    h1 = net.layer(states, 1)
    h2 = net.layer(h1, 2)
    if not torch.isfinite(h1).all() or not torch.isfinite(h2).all():
        raise ArithmeticError("nonfinite token path")
    rows = torch.arange(len(states))
    return tuple(
        torch.stack((h[rows, last], torch.bmm(weights[:, 2:3], h)[:, 0]), dim=1)
        for h in (states, h1, h2)
    )


def verify_batch(net, h0, masks, weights, edges, paths, affected, roles):
    """Replay the four choices, preserving the original batch dimensions.

    Verify the write independently from the boundary lookup. Compare both
    candidate positions across revisions, since a change moves the write.
    """
    common, exact, baseline = True, True, True
    runs = []
    for source in roles:
        states = write(h0, edges, source, affected)
        mark = torch.zeros_like(masks[:, 0])
        last = torch.zeros(len(h0), dtype=torch.long)
        for row, r in zip(affected.tolist(), source.tolist(), strict=True):
            positions = masks[row, r].nonzero(as_tuple=True)[0]
            i, j = positions[0], positions[-1]
            mark[row, j] = True
            last[row] = j
            expected = h0[row, j] * gate(h0[row, i][None])[0]
            exact &= d.same(states[row, j], expected)
        common &= d.same(states[~mark], h0[~mark])
        out = tuple(x[affected] for x in pass_layers(net, states, weights, last))
        baseline &= d.matched(out, [x[affected, source] for x in paths])
        pair = states[affected[:, None], edges[affected, :, 1]]
        runs.append((pair, *out))
    old, changed, undo, again = runs
    return torch.stack([item[-1] for item in runs]), {
        "liveBaseline": baseline,
        "commonIntact": common,
        "actualWrite": exact,
        "liveWriteChanged": not d.same(old[0], changed[0]),
        # Reading a different command position can change the score even
        # without propagation. Compare the same ending in both passes.
        "liveStateChanged": not d.same(old[-1][:, 1], changed[-1][:, 1]),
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
    native = emb.new_empty(n, 2, 2, hidden)
    original_edges = torch.empty_like(native)
    last2 = emb.new_empty(n, 2, hidden)
    mlp = torch.empty_like(native)
    written = torch.empty_like(native)
    cost = torch.empty(n, len(COST_COLUMNS), dtype=torch.long)
    live = emb.new_empty(4, int(affected_all.sum()), 2, hidden)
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
        h0 = raw[1]
        edges = boundaries(mask)
        rows = torch.arange(len(batch))
        original_edges[cut] = h0[rows[:, None, None], edges]
        last2[cut] = raw[2][rows[:, None], edges[:, :, 1]]
        paths = written[cut], mlp[cut], native[cut]
        for role in (0, 1):
            source = torch.full((len(batch),), role, dtype=torch.long)
            states = write(h0, edges, source)
            last = edges[:, role, 1]
            other = torch.ones_like(mask[:, 0])
            other[rows, last] = False
            if not d.same(states[other], h0[other]):
                raise ArithmeticError("write altered unrelated tokens")
            for path, result in zip(
                paths, pass_layers(net, states, w, last), strict=True
            ):
                path[:, role] = result
        affected = affected_all[cut].nonzero(as_tuple=True)[0]
        if len(affected):
            roles = edits[:, affected + offset - start_test]
            runs, proof = verify_batch(net, h0, mask, w, edges, paths, affected, roles)
            live[:, seen : seen + len(affected)] = runs
            proofs.append(proof)
            seen += len(affected)
        print("completed prefix", offset // d.BATCH, flush=True)
    if seen != live.size(1) or not all(
        torch.isfinite(v).all()
        for v in (fields, native, mlp, written, live, original_edges, last2)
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
        edges=original_edges.numpy(),
        last2=last2.numpy(),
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

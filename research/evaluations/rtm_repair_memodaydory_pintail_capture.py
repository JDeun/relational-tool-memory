"""PINTAIL. Compare stopping at a write, the MLP, and the next attention.

All three field means are retained in physical A, B, finish order. Conditioned
branches use identical full prompt shapes. Revision replay checks both
candidate depths directly, independent of the later decision policy.
"""

from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch
from rtm_repair_memodaydory_dowitcher_capture import controls
from rtm_repair_memodaydory_pochard_capture import (
    COST_COLUMNS,
    FLAGS,
    edit_roles,
    means,
    table_sequence,
)
from rtm_repair_memodaydory_redhead_capture import boundaries, gate, write


def unknown(prompts, train_count=256):
    """Pool the two command vocabularies. Keep finish words separate."""
    if not 0 < train_count <= len(prompts):
        raise ValueError("Invalid training size")
    commands, endings = set(), set()
    for text in prompts[:train_count]:
        for j, (a, b) in enumerate(d.spans(text)):
            (endings if j == 2 else commands).update(text[a:b].split())
    flags = np.empty((len(prompts), 3), dtype=np.bool_)
    for i, text in enumerate(prompts):
        for j, (a, b) in enumerate(d.spans(text)):
            vocab = endings if j == 2 else commands
            flags[i, j] = any(w not in vocab for w in text[a:b].split())
    return flags


def prefix(net, batch, weights, fields, plain1):
    """Tap the original MLP during the same baseline pass as the other fields."""
    h = net.w["model.embed_tokens.weight"][batch]
    torch.bmm(weights, h, out=fields[0])
    for layer, target in enumerate((fields[1], plain1, fields[2], None, fields[3])):
        h = net.layer(h, layer)
        if not torch.isfinite(h).all():
            raise ArithmeticError("nonfinite prefix")
        if layer == 0:
            h0 = h.clone()
        if target is not None:
            torch.bmm(weights, h, out=target)
    return h0


def pass_layers(net, states, weights):
    h1 = net.layer(states, 1)
    h2 = net.layer(h1, 2)
    if not torch.isfinite(h1).all() or not torch.isfinite(h2).all():
        raise ArithmeticError("nonfinite branch")
    return tuple(torch.bmm(weights, state) for state in (states, h1, h2))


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
        for row, r in zip(affected.tolist(), source.tolist(), strict=True):
            positions = masks[row, r].nonzero(as_tuple=True)[0]
            i, j = positions[0], positions[-1]
            mark[row, j] = True
            expected = h0[row, j] * gate((h0[row, i] - h0[row, j])[None])[0]
            exact &= d.same(states[row, j], expected)
        common &= d.same(states[~mark], h0[~mark])
        out = tuple(x[affected] for x in pass_layers(net, states, weights))
        baseline &= d.matched(out, [x[affected, source] for x in paths])
        pair = states[affected[:, None], edges[affected, :, 1]]
        runs.append((pair, *out))
    old, changed, undo, again = runs
    return torch.stack([torch.stack([item[i] for item in runs]) for i in (1, 3)]), {
        "liveBaseline": baseline,
        "commonIntact": common,
        "actualWrite": exact,
        "liveWriteChanged": not d.same(old[0], changed[0]),
        # Reading a different command position can change the score even
        # without propagation. Compare the same ending in both passes.
        "liveStateChanged": not d.same(old[-1][:, 2], changed[-1][:, 2]),
        "liveRestored": d.matched(old, undo),
        "liveReapplied": d.matched(changed, again),
    }


@torch.no_grad()
def panel(net, ids, masks, lengths, info, edited, tables):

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
    native = emb.new_empty(n, 2, 3, hidden)
    written = torch.empty_like(native)
    mlp = torch.empty_like(native)
    plain1 = emb.new_empty(n, 3, hidden)
    nonzero = torch.empty(n, 2, dtype=torch.bool)
    cost = torch.empty(n, len(COST_COLUMNS), dtype=torch.long)
    live = emb.new_empty(2, 4, int(affected_all.sum()), 3, hidden)
    seen = 0
    proofs = []
    for offset in range(0, n, d.BATCH):
        cut = slice(offset, offset + d.BATCH)
        width = int(lengths[cut].max())
        batch = ids[cut, :width].contiguous()
        mask = masks[cut, :, :width]
        w = means(mask)
        h0 = prefix(net, batch, w, fields[:, cut], plain1[cut])
        # All branches have the same padded width and original token count.
        cost[cut, ::2] = lengths[cut, None]
        cost[cut, 1::2] = width
        edges = boundaries(mask)
        rows = torch.arange(len(batch))
        paths = written[cut], mlp[cut], native[cut]
        for role in (0, 1):
            source = torch.full((len(batch),), role, dtype=torch.long)
            states = write(h0, edges, source)
            last = edges[:, role, 1]
            # Count the actual FP32 write, not just the chosen route.
            nonzero[cut, role] = (states[rows, last] != h0[rows, last]).any(-1)
            other = torch.ones_like(mask[:, 0])
            other[rows, last] = False
            if not d.same(states[other], h0[other]):
                raise ArithmeticError("write altered unrelated tokens")
            for path, result in zip(paths, pass_layers(net, states, w), strict=True):
                path[:, role] = result
        affected = affected_all[cut].nonzero(as_tuple=True)[0]
        if len(affected):
            roles = edits[:, affected + offset - start_test]
            runs, proof = verify_batch(net, h0, mask, w, edges, paths, affected, roles)
            live[:, :, seen : seen + len(affected)] = runs
            proofs.append(proof)
            seen += len(affected)
        print("completed prefix", offset // d.BATCH, flush=True)
    if seen != live.size(2) or not all(
        torch.isfinite(v).all() for v in (fields, plain1, native, mlp, written, live)
    ):
        raise ArithmeticError("incomplete/nonfinite capture")
    roles = torch.from_numpy(info[start_test:, :, 0])
    records = {}
    flags = {
        k: (any if k in ("liveWriteChanged", "liveStateChanged") else all)(
            row[k] for row in proofs
        )
        for k in proofs[0]
    }
    # An unedited row or mode must retain precisely the original selected branch.
    # Only affected states may come from the live, full-shape replay.
    for key, paths, replay in (
        ("written", written, live[0]),
        ("edit", native, live[1]),
    ):
        before = paths[start_test:][torch.arange(len(edited))[:, None], roles]
        for suffix, value in zip(("New", "Undo", "Again"), replay[1:], strict=True):
            state = before.clone()
            state[targets] = value
            records[key + suffix] = state
        new, undo, again = (records[key + s] for s in ("New", "Undo", "Again"))
        checks = {
            "otherStates": all(
                d.same(before[~targets], v[~targets]) for v in (new, undo, again)
            ),
            "changedStates": not d.same(before[targets], new[targets]),
            "restoredStates": d.same(before, undo),
            "reappliedStates": d.same(new, again),
        }
        for name, ok in checks.items():
            flags[name] = flags.get(name, True) and ok
    if set(flags) != FLAGS or not all(type(v) is bool for v in flags.values()):
        raise ValueError("unexpected state proof")
    cache = {name: v.numpy() for name, v in records.items()}
    cache.update(
        fields=fields.numpy(),
        lengths=lengths.numpy(),
        nonzero=nonzero[start_test:].numpy().copy(),
        native=native.numpy(),
        plain1=plain1.numpy(),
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
    from rtm_repair_memodaydory_pintail_device import verify_bags
    from tokenizers import Tokenizer

    del train
    ht, hv = histories
    if len(prompts) != 1280 or len(ht["tools"]) != 256 or len(hv["tools"]) != 1024:
        raise ValueError("unexpected batch count")
    torch.set_num_threads(6)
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
    if edited.sum() != 128:
        raise ValueError("unexpected edit count")
    # A failed check is retained in the verification record and bars promotion.
    same_bags = verify_bags(tokenizer, prompts)
    cache, proof = panel(net, ids, masks, cost[:, 0], info, edited, table_sequence(hv))
    cache.update(controls(net, ids, masks, prompts))
    cache["unknown"] = unknown(prompts, len(ht["tools"]))
    proof["sameTokenBags"] = bool(same_bags)
    return cache, proof

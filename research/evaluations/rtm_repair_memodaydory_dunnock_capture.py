"""DUNNOCK. Capture physical A/B value paths and replay isolated history edits.

State replay uses fixed physical-branch batches, then selects the restored
source for each independent tool/mode. Only the first held-out batch repeats
all four GDP evaluations. Other rows reconstruct both target values and
select the saved branch. All resulting cost records are logical, not timers.
"""

from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import rtm_repair_memodaydory_dunnock_kernel as k
import rtm_repair_memodaydory_skylark_capture as s
import torch
from rtm_repair_memodaydory_dowitcher_capture import controls
from rtm_repair_memodaydory_pintail_capture import unknown
from rtm_repair_memodaydory_pochard_capture import COST_COLUMNS, FLAGS, means
from rtm_repair_memodaydory_redhead_capture import boundaries


def isolated(net, ids, masks):
    """Reuse exactly identical BOS-plus-finish ID sequences, without retokenizing."""
    unique = {}
    indices = []
    for row, mask in zip(ids, masks[:, 2], strict=True):
        if mask[0] or not mask.any():
            raise ValueError("Missing finish or embedded BOS")
        seq = (int(row[0]), *row[mask].tolist())
        indices.append(unique.setdefault(seq, len(unique)))
    lengths = masks[:, 2].sum(-1) + 1
    table = list(unique)
    features = []
    emb = net.w["model.embed_tokens.weight"]
    for start in range(0, len(table), d.BATCH):
        texts = table[start : start + d.BATCH]
        batch = torch.nn.utils.rnn.pad_sequence(
            [ids.new_tensor(t) for t in texts], batch_first=True
        )
        x = emb[batch]
        for layer in range(5):
            x = net.layer(x, layer)
        for row, text in enumerate(texts):
            features.append(x[row, 1 : len(text)].mean(0))
    index = ids.new_tensor(indices)
    return torch.stack(features)[index], lengths, index


def unedited(net, x, tape):
    h0 = tape.h0
    h1 = net.layer(h0, 1)
    h2 = net.layer(h1, 2)
    h4 = net.layer(net.layer(h2, 3), 4)
    w = tape.weights
    return torch.stack([torch.bmm(w, h) for h in (x, h0, h2, h4)]), torch.bmm(w, h1)


def residual(net, tape, mask):
    """SKYLARK control. Signed residual write followed by ordinary layers 1, 2."""
    edges = boundaries(mask)
    outputs = []
    for role in (0, 1):
        source = torch.full((len(mask),), role, dtype=torch.long)
        states = s.write(tape.h0, edges, source)
        h2 = net.layer(net.layer(states, 1), 2)
        outputs.append(torch.bmm(tape.weights, h2))
    return torch.stack(outputs, 1)


def replay(net, tape, real, native, roles, full):
    b = len(native)
    rows = torch.arange(b)[:, None]
    modes = torch.arange(2)[None, :]
    later = (1 - tape.locations.first)[:, None]
    signs, vh, vi, vj = k.operands(tape.inputs, tape.locations)
    common = exact = baseline = True
    runs = []
    for source in roles:
        if full:
            fresh = k.actual(net.gdp, tape.inputs, tape.locations)
            current = torch.stack(
                [k.pool(net, tape, fresh.read[:, role]) for role in (0, 1)], 1
            )
            baseline &= d.same(current, native) and d.same(fresh.z, real.z)
        else:
            fresh, current = real, native
        common &= fresh.common
        # Recompute the target writes for the selected memories, with the
        # pre-second-write read of that same physical source.
        sign = signs[rows, source]
        first = vi + sign * 0.5 * (vh - vi)
        second = vj + k.feedback(sign, fresh.z[rows, source], vi, vj)
        targets = torch.stack((first, second), 2)
        exact &= fresh.exact and d.same(targets, fresh.targets[rows, source])
        runs.append((targets, current[rows, source]))
    old, new, undo, again = runs
    proof = {
        "liveBaseline": baseline,
        "commonIntact": common,
        "actualWrite": exact,
        "liveWriteChanged": not d.same(old[0], new[0]),
        "liveStateChanged": not d.same(
            old[1][rows, modes, later], new[1][rows, modes, later]
        ),
        "liveRestored": d.matched(old, undo),
        "liveReapplied": d.matched(new, again),
    }
    return tuple(run[1] for run in runs[1:]), proof


def validate(ids, masks, lengths, info, edited, roles):
    n = len(ids)
    start = n - len(edited)
    if (
        info.shape != (n, 2, 15)
        or info.dtype != np.int64
        or not np.isin(info[:, :, 0], (0, 1)).all()
        or not (info[:, :, 0].sum(1) == 1).all()
        or not 0 < start < n
        or start % d.BATCH
        or edited.shape != (n - start, 2)
        or edited.dtype != np.bool_
        or not edited.all()
        or roles.shape != (4, n - start, 2)
        or roles.dtype != torch.long
    ):
        raise ValueError("Expected all held-out modes with aligned split")
    base = torch.from_numpy(info[start:, :, 0])
    if not d.matched(roles, (base, 1 - base, base, 1 - base)):
        raise ValueError("Invalid edit sequence")
    if (
        masks.shape != (n, 3, ids.size(1))
        or masks.dtype != torch.bool
        or masks[:, :, 0].any()
        or (masks.sum(1) > 1).any()
        or not masks.any(-1).all()
        or lengths.shape != (n,)
        or (lengths > ids.size(1)).any()
        or (lengths <= 1).any()
        or (masks.any(1) & (torch.arange(ids.size(1))[None] >= lengths[:, None])).any()
    ):
        raise ValueError("Invalid field masks or lengths")
    return start


@torch.no_grad()
def panel(net, ids, masks, lengths, info, edited, tables):
    n = len(ids)
    roles, independent = tables
    start = validate(ids, masks, lengths, info, edited, roles)
    emb = net.w["model.embed_tokens.weight"]
    if emb.dtype != torch.float32 or emb.device.type != "cpu":
        raise ValueError("Expected CPU FP32")
    width = emb.size(1)
    fields = emb.new_empty(4, n, 3, width)
    plain1 = emb.new_empty(n, 3, width)
    unwritten = torch.empty_like(plain1)
    paths = {
        p: emb.new_empty(n, 2, 3, width)
        for p in ("native", "folded", "frozen", "late", "residual")
    }
    records = {
        "edit" + step: emb.new_empty(n - start, 2, 3, width) for step in s.STEPS[1:]
    }
    cost = torch.empty(n, len(COST_COLUMNS), dtype=torch.long)
    nonzero = torch.empty(n, 2, dtype=torch.bool)
    errors = torch.empty(n, 2, 3, 2, dtype=torch.double)
    solo, solo_lengths, solo_index = isolated(net, ids, masks)
    proofs = []
    for offset in range(0, n, d.BATCH):
        cut = slice(offset, offset + d.BATCH)
        size = int(lengths[cut].max())
        mask = masks[cut, :, :size]
        x = emb[ids[cut, :size]]
        tape = k.prepare(net, x, mask, means(mask))
        fields[:, cut], plain1[cut] = unedited(net, x, tape)
        unwritten[cut] = k.pool(net, tape, tape.inputs.base)
        values, real, errors[cut] = k.capture_paths(net, tape)
        if not real.common or not real.exact:
            raise ArithmeticError("Unexpected GDP write")
        for name, v in values.items():
            paths[name][cut] = v
        paths["residual"][cut] = residual(net, tape, mask)
        _, _, vi, vj = k.operands(tape.inputs, tape.locations)
        nonzero[cut] = (real.targets != torch.stack((vi, vj), 2)).flatten(2).any(2)
        cost[cut, ::2] = lengths[cut, None]
        cost[cut, 1::2] = size
        if offset >= start:
            part = slice(offset - start, offset - start + len(x))
            updates, proof = replay(
                net, tape, real, values["native"], roles[:, part], offset == start
            )
            proofs.append(proof)
            for dest, update in zip(records.values(), updates, strict=True):
                dest[part] = update
        del tape, real, values
        print("completed prefix", offset // d.BATCH, flush=True)
    tensors = {
        **paths,
        **records,
        "fields": fields,
        "plain1": plain1,
        "unwritten": unwritten,
        "isolated": solo,
        "isolatedIndex": solo_index,
        "isolatedLengths": solo_lengths,
        "lengths": lengths,
        "fieldMask": masks,
        "cost": cost,
        "nonzero": nonzero[start:],
        "foldError": errors,
    }
    if not all(torch.isfinite(v).all() for v in tensors.values()):
        raise ArithmeticError("Nonfinite capture")
    flags = {key: all(p[key] for p in proofs) for key in proofs[0]}
    for key in ("liveWriteChanged", "liveStateChanged"):
        flags[key] = proofs[0][key]
    before = paths["native"][start:][torch.arange(n - start)[:, None], roles[0]]
    flags.update(
        otherStates=independent,
        changedStates=not d.same(before, records["editNew"]),
        restoredStates=d.same(before, records["editUndo"]),
        reappliedStates=d.same(records["editNew"], records["editAgain"]),
    )
    if set(flags) != FLAGS or not all(type(v) is bool for v in flags.values()):
        raise ValueError("Unexpected state proof")
    cache = {name: v.numpy() for name, v in tensors.items()}
    # Backward-compatible aliases for the common training code.
    cache.update(written=cache["native"], mlp=cache["frozen"], edited=edited, info=info)
    return cache, flags


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_dunnock_device import verify_bags
    from rtm_repair_memodaydory_gudgeon_policy import memory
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
    edited = np.ones((len(hv["tools"]), 2), dtype=np.bool_)
    # A failed check is retained in the verification record and bars promotion.
    same_bags = verify_bags(tokenizer, prompts)
    cache, proof = panel(
        net, ids, masks, cost[:, 0], info, edited, s.table_sequence(hv)
    )
    cache.update(controls(net, ids, masks, prompts))
    cache["unknown"] = unknown(prompts, len(ht["tools"]))
    proof["sameTokenBags"] = bool(same_bags)
    return cache, proof

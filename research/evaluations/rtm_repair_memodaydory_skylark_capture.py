"""SKYLARK. Write either sign to the earlier command and read the later one.

Each tool/mode edit is isolated in its own copy of the original evidence.
Rows are packed only after checking the rest of each memory. All held-out
writes are replayed. Full downstream replay is restricted to the first
held-out batch, with two cached physical branches used elsewhere.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch
from rtm_repair_memodaydory_dowitcher_capture import controls
from rtm_repair_memodaydory_pintail_capture import pass_layers, prefix, unknown
from rtm_repair_memodaydory_pochard_capture import COST_COLUMNS, FLAGS, means
from rtm_repair_memodaydory_redhead_capture import boundaries

STEPS = ("Old", "New", "Undo", "Again")


def table_sequence(history):
    """Re-infer each isolated edit, undo and reapplication from raw records."""
    from rtm_repair_memodaydory_gudgeon_policy import memory

    frozen = deepcopy(history)
    tools = np.asarray(history["tools"])
    count = len(history["events"])
    if set(tools.tolist()) != set(range(count)):
        raise ValueError("Every tool must have validation rows")
    prior = memory(history)
    grouped = [prior.copy() for _ in STEPS]
    isolated = True
    for tool in range(count):
        for mode in (0, 1):
            mask = np.zeros(prior.shape[:2], dtype=np.bool_)
            mask[tools == tool, mode] = True
            current = deepcopy(frozen)
            for step, source in enumerate((1 - mode, mode, 1 - mode), 1):
                for field in ("events", "refs"):
                    current[field][tool][mode] = deepcopy(frozen[field][tool][source])
                table = memory(current)
                isolated &= np.array_equal(table[~mask], prior[~mask])
                if (
                    not isolated
                    or not np.array_equal(table[:, :, 1:], prior[:, :, 1:])
                    or not np.array_equal(
                        table[:, :, 0] != prior[:, :, 0], mask & bool(step % 2)
                    )
                ):
                    raise ValueError("An edit must change just its target's source")
                grouped[step][mask] = table[mask]
    if history != frozen:
        raise ValueError("Original history mutated")
    return torch.from_numpy(np.stack([x[:, :, 0] for x in grouped])), bool(isolated)


def ordered(edges):
    """Find the physical field that occurs first and its two offsets."""
    rows = torch.arange(len(edges))
    first = edges[:, :, 0].argmin(1)
    left, right = edges[rows, first].unbind(-1)
    if not ((left <= right) & (right < edges[rows, 1 - first, 0])).all():
        raise ValueError("Overlapping or interleaved command spans")
    return first, left, right


def write(h0, edges, source):
    if (
        source.shape != (len(h0),)
        or source.dtype != torch.long
        or not ((source == 0) | (source == 1)).all()
    ):
        raise ValueError("Invalid physical source")
    first, left, right = ordered(edges)
    rows = torch.arange(len(h0))
    delta = h0[rows, left] - h0[rows, right]
    shift = 0.5 * torch.tanh(
        delta / (delta.square().mean(-1, keepdim=True) + 1e-5).sqrt()
    )
    factor = torch.where((source == first)[:, None], 1 + shift, 1 - shift)
    state = h0.clone()
    state[rows, right] *= factor
    return state


def check_targets(h0, masks):
    """Build an independent per-row oracle directly from token masks."""
    n = len(h0)
    first = torch.empty(n, dtype=torch.long)
    left = torch.empty_like(first)
    last = torch.empty_like(first)
    expected = h0.new_empty(n, 2, h0.size(-1))
    for i, m in enumerate(masks):
        a, b = (field.nonzero(as_tuple=True)[0] for field in m[:2])
        r = int(b[0] < a[0])
        positions = (a, b)[r]
        first[i] = r
        left[i], last[i] = positions[0], positions[-1]
    # Preserve the batch shape for exact FP32 comparisons on every CPU.
    rows = torch.arange(n)
    end = h0[rows, last]
    x = h0[rows, left] - end
    shift = torch.tanh(x / (x.square().mean(-1, keepdim=True) + 1e-5).sqrt()) * 0.5
    expected[rows, first] = end * (1 + shift)
    expected[rows, 1 - first] = end * (1 - shift)
    return first, last, expected


def replay(net, h0, mask, w, edges, paths, roles, full):
    """Verify all four histories for one mode with identical batch shapes."""
    rows = torch.arange(len(h0))
    first, last, expected = check_targets(h0, mask)
    keep = torch.ones_like(mask[:, 0])
    keep[rows, last] = False
    common = exact = baseline = True
    runs = []
    for source in roles:
        state = write(h0, edges, source)
        common &= d.same(state[keep], h0[keep])
        target = state[rows, last]
        exact &= d.same(target, expected[rows, source])
        cached = tuple(path[rows, source] for path in paths)
        if full:
            values = pass_layers(net, state, w)
        else:
            values = (torch.bmm(w, state), *cached[1:])
        baseline &= d.matched(values, cached)
        runs.append((target, *values))
    old, new, undo, again = runs
    return runs, {
        "commonIntact": common,
        "actualWrite": exact,
        "liveBaseline": baseline,
        "liveWriteChanged": not d.same(old[0], new[0]),
        "liveStateChanged": not d.same(
            old[-1][rows, 1 - first], new[-1][rows, 1 - first]
        ),
        "liveRestored": d.matched(old, undo),
        "liveReapplied": d.matched(new, again),
    }


@torch.no_grad()
def panel(net, ids, masks, lengths, info, edited, tables):
    n = len(ids)
    start = n - len(edited)
    roles, isolated = tables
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
        raise ValueError("Expected two opposite roles and all validation edits")
    base = torch.from_numpy(info[start:, :, 0])
    if not d.matched(roles, (base, 1 - base, base, 1 - base)):
        raise ValueError("Invalid role sequence")
    if (
        masks.shape != (n, 3, ids.size(1))
        or masks.dtype != torch.bool
        or masks[:, :, 0].any()
        or (masks.sum(1) > 1).any()
        or lengths.shape != (n,)
        or (lengths > ids.size(1)).any()
        or (lengths <= 1).any()
        or (masks.any(1) & (torch.arange(ids.size(1))[None] >= lengths[:, None])).any()
    ):
        raise ValueError("Invalid token dimensions or padding")
    emb = net.w["model.embed_tokens.weight"]
    if emb.device.type != "cpu" or emb.dtype != torch.float32:
        raise ValueError("Expected CPU FP32")
    hidden = emb.size(1)
    fields = emb.new_empty(4, n, 3, hidden)
    plain1 = emb.new_empty(n, 3, hidden)
    written = emb.new_empty(n, 2, 3, hidden)
    mlp = torch.empty_like(written)
    native = torch.empty_like(written)
    records = {
        key + suffix: torch.empty_like(written[start:])
        for key in ("edit", "written")
        for suffix in STEPS[1:]
    }
    cost = torch.empty(n, len(COST_COLUMNS), dtype=torch.long)
    nonzero = torch.empty(n, 2, dtype=torch.bool)
    proofs = []
    for offset in range(0, n, d.BATCH):
        cut = slice(offset, offset + d.BATCH)
        width = int(lengths[cut].max())
        mask = masks[cut, :, :width]
        batch = ids[cut, :width].contiguous()
        w = means(mask)
        h0 = prefix(net, batch, w, fields[:, cut], plain1[cut])
        cost[cut, ::2] = lengths[cut, None]
        cost[cut, 1::2] = width
        edges = boundaries(mask)
        _, _, last = ordered(edges)
        rows = torch.arange(len(batch))
        keep = torch.ones_like(mask[:, 0])
        keep[rows, last] = False
        paths = written[cut], mlp[cut], native[cut]
        for role in (0, 1):
            states = write(h0, edges, torch.full((len(batch),), role, dtype=torch.long))
            nonzero[cut, role] = (states[rows, last] != h0[rows, last]).any(-1)
            if not d.same(states[keep], h0[keep]):
                raise ArithmeticError("Write changed unrelated tokens")
            for path, value in zip(paths, pass_layers(net, states, w), strict=True):
                path[:, role] = value
        if offset >= start:
            part = slice(offset - start, offset - start + len(batch))
            for mode in (0, 1):
                runs, proof = replay(
                    net,
                    h0,
                    mask,
                    w,
                    edges,
                    paths,
                    roles[:, part, mode],
                    offset == start,
                )
                for suffix, run in zip(STEPS[1:], runs[1:], strict=True):
                    records["written" + suffix][part, mode] = run[1]
                    records["edit" + suffix][part, mode] = run[-1]
                proofs.append(proof)
        print("completed prefix", offset // d.BATCH, flush=True)
    if not all(
        torch.isfinite(v).all()
        for v in (fields, plain1, written, mlp, native, *records.values())
    ):
        raise ArithmeticError("Nonfinite capture")
    flags = {k: all(x[k] for x in proofs) for k in proofs[0]}
    for name in ("liveStateChanged", "liveWriteChanged"):
        # Require the effect in actual downstream replay, not just cached rows.
        flags[name] = all(x[name] for x in proofs[:2])
    flags["otherStates"] = isolated
    rows = torch.arange(len(edited))[:, None]
    for key, path in (("written", written), ("edit", native)):
        before = path[start:][rows, base]
        new, undo, again = (records[key + s] for s in STEPS[1:])
        for name, ok in (
            ("changedStates", not d.same(before, new)),
            ("restoredStates", d.same(before, undo)),
            ("reappliedStates", d.same(new, again)),
        ):
            flags[name] = flags.get(name, True) and ok
    if set(flags) != FLAGS or not all(type(v) is bool for v in flags.values()):
        raise ValueError("Unexpected state proof")
    cache = {k: v.numpy() for k, v in records.items()}
    cache.update(
        fields=fields.numpy(),
        plain1=plain1.numpy(),
        written=written.numpy(),
        mlp=mlp.numpy(),
        native=native.numpy(),
        cost=cost.numpy(),
        fieldMask=masks.numpy(),
        lengths=lengths.numpy(),
        nonzero=nonzero[start:].numpy().copy(),
        info=info,
        edited=edited,
    )
    return cache, flags


@torch.no_grad()
def capture(checkpoint, prompts, histories, train):
    from rtm_repair_memodaydory_duet_capture import load_native
    from rtm_repair_memodaydory_gudgeon_policy import memory
    from rtm_repair_memodaydory_skylark_device import verify_bags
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
    cache, proof = panel(net, ids, masks, cost[:, 0], info, edited, table_sequence(hv))
    cache.update(controls(net, ids, masks, prompts))
    cache["unknown"] = unknown(prompts, len(ht["tools"]))
    proof["sameTokenBags"] = bool(same_bags)
    return cache, proof

"""SCAUP. Run each physical source on its own ordered layer-zero token subset.

Each field mask is derived from the original full-text offsets. The two
interventions are diagnostic branches, not two observations of the device.
No current device result, hidden question or training label enters capture.
"""

from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_dovekie_capture as d
import torch

FLAGS = frozenset(
    (
        "otherStates",
        "changedStates",
        "restoredStates",
        "reappliedStates",
        "liveBaseline",
        "commonIntact",
        "actualWrite",
        "liveWriteChanged",
        "liveStateChanged",
        "liveRestored",
        "liveReapplied",
    )
)
COST_COLUMNS = ("full", "fullWidth", "A", "AWidth", "B", "BWidth")


class Route(NamedTuple):
    states: torch.Tensor
    weights: torch.Tensor
    lengths: torch.Tensor


def means(mask):
    count = mask.sum(-1, keepdim=True)
    if (count <= 0).any():
        raise ValueError("empty field")
    return mask.float() / count


def pack(layer0, masks, role):
    """Gather a command and the ending in text order with right padding."""
    if (
        role not in (0, 1)
        or masks.shape != (len(layer0), 3, layer0.size(1))
        or masks.dtype != torch.bool
    ):
        raise ValueError("expected original token masks and one source")
    if masks[:, :, 0].any() or (masks.sum(1) > 1).any():
        raise ValueError("overlap or BOS in a field")
    fields = masks[:, [role, 2]]
    selected = fields.any(1)
    lengths = selected.sum(1)
    width = int(lengths.max())
    rows, original = selected.nonzero(as_tuple=True)
    positions = selected.long().cumsum(1)[rows, original] - 1
    states = layer0.new_zeros(len(layer0), width, layer0.size(2))
    states[rows, positions] = layer0[rows, original]
    weights = layer0.new_zeros(len(layer0), 2, width)
    weights[rows, :, positions] = means(fields)[rows, :, original]
    return Route(states, weights, lengths)


def pass_layers(net, route):
    x, w, _ = route
    h1 = net.layer(x, 1)
    h2 = net.layer(h1, 2)
    if not torch.isfinite(h1).all() or not torch.isfinite(h2).all():
        raise ArithmeticError("nonfinite token path")
    return torch.bmm(w, h1), torch.bmm(w, h2)


def table_sequence(history):
    """Every revision starts from the original evidence, without mutating it."""
    from rtm_repair_memodaydory_gudgeon_policy import memory, revise

    frozen = deepcopy(history)
    tables = []
    for change in (False, True, False, True):
        now = revise(history) if change else history
        if now["audit"] != frozen["audit"]:
            raise ValueError("audit unexpectedly revised")
        tables.append(memory(now))
    if history != frozen:
        raise ValueError("history mutated")
    return tables


def edit_roles(prior, mask, tables):
    if (
        mask.dtype != np.bool_
        or mask.shape != prior.shape[:2]
        or mask[:, 1].any()
        or not mask[:, 0].any()
    ):
        raise ValueError("one edited mode on the first held-out tool required")
    roles = []
    for table, edit in zip(tables, (False, True, False, True), strict=True):
        if (
            table.shape != prior.shape
            or table.dtype != prior.dtype
            or not np.array_equal(table[:, :, 1:], prior[:, :, 1:])
        ):
            raise ValueError("non-source information changed")
        x = table[:, :, 0]
        if not np.isin(x, (0, 1)).all() or not np.array_equal(
            x != prior[:, :, 0], mask if edit else np.zeros_like(mask)
        ):
            raise ValueError("incorrect source revision")
        roles.append(torch.from_numpy(x[:, 0].copy()))
    return torch.stack(roles)


def rerun(net, h0, masks, affected, source):
    """Replay only the chosen branch for targets, keeping original GEMM shapes.

    Empty rows replace unrelated cases so neither their states nor a different
    batch shape affect exact FP32 comparisons. These padded rows still cost work.
    """
    output = h0.new_empty(len(affected), 2, h0.size(-1))
    intermediate = torch.empty_like(output)
    for role in (0, 1):
        choose = source == role
        if not choose.any():
            continue
        rows = affected[choose]
        # Rebuild from the unselected prefix, never from a cached branch.
        route = pack(h0, masks, role)
        inputs = torch.zeros_like(route.states)
        inputs[rows] = route.states[rows]
        first, last = pass_layers(net, Route(inputs, route.weights, route.lengths))
        intermediate[choose] = first[rows]
        output[choose] = last[rows]
    return intermediate, output


def written(routes, row, role):
    path = routes[role]
    return path.states[row, : int(path.lengths[row])]


def verify_batch(net, h0, masks, routes, native, mlp, affected, roles):
    """Check the actual write and both downstream activations at all four steps."""
    runs = [rerun(net, h0, masks, affected, source) for source in roles]
    i, j = roles[:2]
    baseline, edited, undo, again = runs
    base = (mlp[affected, i], native[affected, i])
    swapped = (mlp[affected, j], native[affected, j])
    original_ok, common_ok, modified = True, True, False
    for n, row in enumerate(affected.tolist()):
        ending = h0[row, masks[row, 2]]
        orig = written(routes, row, int(i[n]))
        new = written(routes, row, int(j[n]))
        modified |= not d.same(orig, new)
        for role, values in ((int(i[n]), orig), (int(j[n]), new)):
            original_ok &= d.same(values, h0[row, masks[row, role] | masks[row, 2]])
            common_ok &= d.same(values[-len(ending) :], ending)
    return runs, {
        "liveBaseline": d.matched(baseline, base) and d.matched(edited, swapped),
        "commonIntact": common_ok,
        "actualWrite": original_ok,
        "liveWriteChanged": modified,
        "liveStateChanged": not d.same(baseline[1], edited[1]),
        "liveRestored": d.matched(baseline, undo),
        "liveReapplied": d.matched(edited, again),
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
    mlp = torch.empty_like(native)
    pooled = torch.empty_like(native)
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
        cost[cut, 0] = lengths[cut]
        cost[cut, 1] = width
        routes = [pack(raw[1], mask, r) for r in (0, 1)]
        for role, route in enumerate(routes):
            mlp[cut, role], native[cut, role] = pass_layers(net, route)
            pair = fields[1, cut][:, [role, 2]]
            pooled[cut, role] = net.layer(net.layer(pair, 1), 2)
            cost[cut, 2 + 2 * role] = route.lengths
            cost[cut, 3 + 2 * role] = route.states.size(1)
        affected = affected_all[cut].nonzero(as_tuple=True)[0]
        if len(affected):
            roles = edits[:, affected + offset - start_test]
            runs, proof = verify_batch(
                net, raw[1], mask, routes, native[cut], mlp[cut], affected, roles
            )
            live[:, seen : seen + len(affected)] = torch.stack([r[1] for r in runs])
            proofs.append(proof)
            seen += len(affected)
        print("completed prefix", offset // d.BATCH, flush=True)
    if seen != live.size(1) or not all(
        torch.isfinite(v).all() for v in (fields, native, mlp, pooled, live)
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
        native=native.numpy(),
        mlp=mlp.numpy(),
        pooled=pooled.numpy(),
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
    if len(prompts) != 512 or any(len(t["tools"]) != 256 for t in (ht, hv)):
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
    if edited.sum() != 32:
        raise ValueError("unexpected edit count")
    return panel(net, ids, masks, cost[:, 0], info, edited, table_sequence(hv))

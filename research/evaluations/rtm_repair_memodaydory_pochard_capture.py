"""POCHARD. Inject a signed contrast into the contextual ending at layer 0.

Keep every token and the full, ordered context. Both signs are evaluated
for audit. The source is selected later using the evidence available to a
single request. No training label or current device signal enters capture.
"""

from copy import deepcopy
from pathlib import Path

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


def means(mask):
    count = mask.sum(-1, keepdim=True)
    if (count <= 0).any():
        raise ValueError("empty field")
    return mask.float() / count


def write(h0, end, fields, source):
    """Copy the full prefix and modify only the marked ending positions."""
    if (
        source.shape != (len(h0),)
        or source.dtype != torch.long
        or not ((source == 0) | (source == 1)).all()
        or end.dtype != torch.bool
        or end.shape != h0.shape[:2]
        or fields.shape != (len(h0), 3, h0.size(-1))
    ):
        raise ValueError("invalid source or field shape")
    batch = torch.arange(len(h0))
    change = (fields[batch, source] - fields[batch, 1 - source]) * 0.5
    states = h0.clone()
    rows, pos = end.nonzero(as_tuple=True)
    states[rows, pos] += change[rows]
    return states


def pass_layers(net, states, weights):
    """Read the same ending mask immediately and after each downstream layer."""
    h1 = net.layer(states, 1)
    h2 = net.layer(h1, 2)
    if not torch.isfinite(h1).all() or not torch.isfinite(h2).all():
        raise ArithmeticError("nonfinite token path")
    return tuple(torch.bmm(weights[:, 2:3], x)[:, 0] for x in (states, h1, h2))


def table_sequence(history):
    """Every revision starts from the original evidence, without mutating it."""
    from rtm_repair_memodaydory_gudgeon_policy import memory, revise

    frozen = deepcopy(history)
    tables = []
    for change in (False, True, False, True):
        now = revise(history) if change else history
        if now.keys() != frozen.keys() or any(
            now[k] != frozen[k] for k in frozen if k not in ("events", "refs")
        ):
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


def verify_batch(net, h0, end, weights, fields, paths, affected, roles):
    """Rebuild the four selected paths at the original batch/sequence shape.

    Only the edited tool contributes new records. The rest of each replay
    batch is unmodified context, preserving the matrix multiplication shape.
    """
    common, exact, baseline = True, True, True
    runs = []
    for source in roles:
        selection = torch.zeros(len(h0), dtype=torch.long)
        selection[affected] = source
        mark = torch.zeros_like(end)
        mark[affected] = end[affected]
        states = write(h0, mark, fields, selection)
        common &= d.same(states[~mark], h0[~mark])
        for row, r in zip(affected.tolist(), source.tolist(), strict=True):
            contrast = (fields[row, 0] - fields[row, 1]) / 2
            expected = h0[row, end[row]] + (-contrast if r else contrast)
            exact &= d.same(states[row, end[row]], expected)
        out = tuple(x[affected] for x in pass_layers(net, states, weights))
        baseline &= d.matched(out, [x[affected, source] for x in paths])
        runs.append((states[mark], *out))
    old, changed, undo, again = runs
    return torch.stack([item[-1] for item in runs]), {
        "liveBaseline": baseline,
        "commonIntact": common,
        "actualWrite": exact,
        "liveWriteChanged": not d.same(old[0], changed[0]),
        "liveStateChanged": not d.same(old[-1], changed[-1]),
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
        h0, end, summaries = raw[1], mask[:, 2], fields[1, cut]
        paths = written[cut], mlp[cut], native[cut]
        for role in (0, 1):
            source = torch.full((len(batch),), role, dtype=torch.long)
            states = write(h0, end, summaries, source)
            if not d.same(states[~end], h0[~end]):
                raise ArithmeticError("write altered non-ending positions")
            for path, result in zip(paths, pass_layers(net, states, w), strict=True):
                path[:, role] = result
        affected = affected_all[cut].nonzero(as_tuple=True)[0]
        if len(affected):
            roles = edits[:, affected + offset - start_test]
            runs, proof = verify_batch(
                net, h0, end, w, summaries, paths, affected, roles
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

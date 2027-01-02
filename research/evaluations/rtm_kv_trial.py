"""Stream Qwen3 layers. Never pass held-out answers to the cache selector."""

import json
import math
import sys

import numpy as np
import rtm_kv_network as net
import rtm_kv_router as router
import torch
from rtm_kv_inputs import digit_tokens, inputs, layout
from rtm_qwen3_stream import DIGEST, block, load
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

SPARSE = ("nearest", "random", "delta", "linked", "removed", "reverse")
CUTS = {1: 2, 7: 4, 16: 8}


def features(items, ids, new, old, active):
    # change at the preceding block is visible on previously updated rows only
    rows = []
    for j, i in enumerate(ids):
        r = items[i]
        opt = np.array(r.options(), dtype=np.int64)
        opt = opt[active[j, opt].numpy()]
        a = old[i, opt].double()
        b = new[j, opt].double()
        x = np.column_stack(
            (
                (b - a).square().mean(-1).sqrt().numpy(),
                a.square().mean(-1).sqrt().numpy(),
                r.relative(opt),
            )
        )
        rows.append((opt, x))
    return rows


def regress(data, old, updated, ids):
    target = [
        (updated[j, opt].double() - old[i, opt].double())
        .square()
        .mean(1)
        .sqrt()
        .numpy()
        for j, (i, (opt, _)) in enumerate(zip(ids, data, strict=True))
    ]
    x = np.vstack([f for _, f in data])
    return [router.fit(x, np.concatenate(target), linked=b) for b in (True, False)]


def choose(route, item, opt, x, weights, i):
    check = 0.0
    coef, removed = weights
    if route == "nearest":
        score = -opt
    elif route == "random":
        score = np.random.default_rng([507103001, item.repeat, item.index, i]).random(
            len(opt)
        )
    elif route == "delta":
        score = x[:, 0]
    elif route == "removed":
        score = router.score(x, removed, linked=False)
    elif route in ("linked", "reverse"):
        score = router.score(x, coef, reverse=route == "reverse")
    else:
        raise ValueError(route)
    k = math.ceil(len(item.options()) / CUTS[i])

    def top(s):
        return np.sort(opt[np.argsort(-np.round(s, 8), kind="stable")[:k]])

    result = top(score)
    if route == "linked":
        external = router.equivalent(x, coef)
        check = float(np.max(abs(external - score)))
        if check > 1e-8 or not np.array_equal(top(external), result):
            raise ValueError("outside selection")
    return result.tolist(), check


def sliced(rot, count):
    return tuple(t[:count] for t in rot)


def last(items, ids, h, new=True):
    return torch.stack([h[j, items[k].ends(new)] for j, k in enumerate(ids)])


def compact(r):
    return {
        "repeat": r.repeat,
        "index": r.index,
        "edit": int(r.old != r.new),
        "n": len(r.new),
        "old_n": len(r.old),
        "start": r.edit,
        "predictions": {"direct": r.direct},
        "margins": {},
        "route": {},
        "patch": {},
    }


def put(row, key, values):
    row["predictions"][key] = net.decode(values)
    row["margins"][key] = (values[:, 1] - values[:, 0]).tolist()


def patch(log, key, before, after, keep):
    for x, y in zip(before, after, strict=True):
        if x.shape != y.shape:
            raise ValueError("patch shape")
        size = net.cycle(x, y, keep)
        row_bytes = keep.sum(1).numpy() * x[0, 0].numel() * x.element_size()
        assert int(row_bytes.sum()) == size
        for row, n in zip(log, row_bytes, strict=True):
            row["patch"][key] = row["patch"].get(key, 0) + int(n)


def setup(items, tensors, rotary):
    rows = [compact(r) for r in items]
    ids = [j for j, r in enumerate(items) if r.old != r.new]
    n = sum(items[j].kind == "test" for j in ids)
    m = n + sum(items[j].kind == "length" for j in ids)
    assert len(ids) == 26 and n == 16 and m == 18
    data = []
    for changed in (False, True):
        matrix, pos, act, mask = layout(items, changed)
        pick = ids if changed else np.arange(len(items))
        h = net.initial(tensors, matrix[pick])
        rot = rotary(h, torch.tensor(pos[pick]))
        data.append((h, torch.tensor(act[pick]), torch.tensor(mask[pick]), rot))
    return rows, ids, n, m, data


def record_first_layer(
    log, items, ids, old_kv, new_kv, old_att, new_att, old_valid, new_valid
):
    def unpack(att, valid):
        restored = att.new_zeros((*valid.shape, att.size(-1)))
        restored[valid] = att
        return restored

    a, b = unpack(old_att, old_valid), unpack(new_att, new_valid)
    for j, i in enumerate(ids):
        later = slice(items[i].edit + 1, len(items[i].new) - 2)
        err = [
            net.err(u[i, later], v[j, later])
            for u, v in zip(old_kv, new_kv, strict=True)
        ]
        delta = float((a[i, later] - b[j, later]).abs().max())
        log[j]["first"] = {"suffix_kv_error": max(err), "attention_change": delta}


@torch.inference_mode()
def trial(tag, model):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    c, tok, tensors = model

    def encode(s):
        return tok.encode(s, add_special_tokens=False)

    items = inputs(encode)
    digits = digit_tokens(encode)
    rotary = Qwen3RotaryEmbedding(c)
    rows, ids, n, m, data = setup(items, tensors, rotary)
    updated = [rows[i] for i in ids]
    (old, valid, mask, rot), (fresh, new_valid, new_mask, new_rot) = data
    del data
    suffix = new_valid[:m] & (
        torch.arange(fresh.size(1))[None]
        >= torch.tensor([items[k].edit for k in ids[:m]])[:, None]
    )
    prefix = fresh[:m]
    fits = {}
    options = {}
    sparse = {}
    logs = []
    active = {}
    cal = None
    hfnumerical = []
    original_index = ids[0]
    # One uninterrupted branch is independently checked against the library.
    hf = fresh[:1, : len(items[original_index].new) - 1].clone()
    pos = torch.arange(hf.size(1))[None]
    hfrot = rotary(hf, pos)
    sizes = []
    for layer_id in range(c.num_hidden_layers):
        layer = block(c, tensors, layer_id)
        old, base, old_att = net.step(layer, old, valid, mask, rot)
        fresh, full, new_att = net.step(layer, fresh, new_valid, new_mask, new_rot)
        hf = layer(
            hf,
            position_embeddings=hfrot,
            attention_mask=None,
            position_ids=pos,
            use_cache=False,
        )
        hfnumerical.append(net.err(hf, fresh[:1, : hf.size(1)]))
        size = sum(u[0, 0].numel() * u.element_size() for u in base)
        sizes.append(size)
        if layer_id == 0:
            record_first_layer(
                updated, items, ids[:n], base, full, old_att, new_att, valid, new_valid
            )
        if layer_id in CUTS:
            weight = regress(cal, old, fresh[m:], ids[m:])
            fits[layer_id] = [w.tolist() for w in weight]
        if layer_id + 1 in CUTS:
            cal = features(items, ids[m:], fresh[m:], old, new_valid[m:])
        snapshot = tuple(v[ids[:m]] for v in base)
        prefix, cache, _ = net.step(
            layer, prefix, suffix, new_mask[:m], sliced(new_rot, m), snapshot
        )
        patch(updated[:m], "prefix", snapshot, cache, suffix)
        # Reuse unchanged residuals only for the exact-path comparison.
        same = torch.where(suffix[..., None], prefix, old[ids[:m]])
        exact = [net.err(fresh[:m][new_valid[:m]], same[new_valid[:m]])]
        for x, y in zip(full, cache, strict=True):
            exact.append(net.err(x[:m][new_valid[:m]], y[new_valid[:m]]))
        logs.append(exact)
        del same, full, old_att, new_att, cache
        base16 = tuple(v[:n] for v in snapshot)
        for name in SPARSE:
            if layer_id == 0:
                # Shared first suffix block. Account for it on every path.
                sparse[name] = prefix[:n]
                active[name] = suffix[:n]
                for r in updated[:n]:
                    r["patch"][name] = r["patch"]["prefix"]
            else:
                if layer_id in CUTS:
                    selected = torch.zeros_like(suffix[:n])
                    for j, (opt, x) in enumerate(options[name]):
                        item = items[ids[j]]
                        keep, err = choose(name, item, opt, x, weight, layer_id)
                        assert len(keep) == math.ceil(
                            len(item.options()) / CUTS[layer_id]
                        )
                        selected[j, [item.edit, *keep, *item.ends(True)]] = True
                        updated[j]["route"].setdefault(name, []).append(keep)
                        if name == "linked":
                            updated[j].setdefault("outside_error", []).append(err)
                    assert not (selected & ~active[name]).any()
                    active[name] = selected
                sparse[name], mem, _ = net.step(
                    layer,
                    sparse[name],
                    active[name],
                    new_mask[:n],
                    sliced(new_rot, n),
                    base16,
                )
                patch(updated[:n], name, base16, mem, active[name])
                del mem
            if layer_id + 1 in CUTS:
                options[name] = features(
                    items, ids[:n], sparse[name], old, active[name]
                )
        del snapshot, base16, base, layer
        if layer_id in (0, 6, 15, 22, 27):
            print("completed block", layer_id + 1, file=sys.stderr, flush=True)
    before = last(items, list(range(len(items))), old, False)
    h1 = last(items, ids[:m], fresh[:m])
    h2 = last(items, ids[:m], prefix)
    branches = {"full": h1, "prefix": h2}
    for key, z in sparse.items():
        branches[key] = last(items, ids[:n], z)
    del old, fresh, sparse, prefix
    res = net.logits(c, tensors, before, digits)
    for row, v in zip(rows, res, strict=True):
        for name in ("old", "full", "prefix", *SPARSE):
            put(row, name, v)
    for key, z in branches.items():
        prev = before[ids[: len(z)]]
        patch(
            updated[: len(z)],
            key,
            [prev],
            [z],
            torch.ones(z.shape[:2], dtype=torch.bool),
        )
        out = net.logits(c, tensors, z, digits)
        for j in range(len(z)):
            put(updated[j], key, out[j])
    errors, tokens, size = net.full_compare(c, tensors, h1, h2)
    for j in range(m):
        row = updated[j]
        row["logit_error"] = errors[j]
        row["argmax_diff"] = tokens[j]
        if j >= n:
            for k in SPARSE:
                row["predictions"][k] = row["predictions"]["prefix"]
                row["margins"][k] = row["margins"]["prefix"]
                row["patch"][k] = row["patch"]["prefix"]
    return {
        "tag": tag,
        "digest": DIGEST[tag],
        "layers": c.num_hidden_layers,
        "kv_bytes_per_row": sizes,
        "width": valid.size(1),
        "hidden": c.hidden_size,
        "vocab": size,
        "digits": digits,
        "rows": rows[:32],
        "length": rows[32:34],
        "calibration": [[r["old_n"], r["n"]] for r in rows[34:]],
        "fit": fits,
        "exact_error": logs,
        "hf_error": hfnumerical,
    }


if __name__ == "__main__":
    tag = sys.argv[1]
    result = trial(tag, load(tag))
    with open(sys.argv[2], "x", encoding="utf8") as f:
        print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2), file=f)

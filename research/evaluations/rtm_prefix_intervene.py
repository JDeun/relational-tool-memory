"""R5871/72. One frozen residual adapter with two separately encoded keys and swappable roles."""

from time import perf_counter

import numpy as np
import rtm_prefix_attention as core
import rtm_prefix_run as run
import torch


def endpoint(block, net, ids):
    seen = []

    def keep(module, args):
        seen.append(args[0][:, -1].clone())

    with block.register_forward_pre_hook(keep):
        net(input_ids=ids, use_cache=False, logits_to_keep=1)
    if len(seen) != 1 or not torch.isfinite(seen[0]).all():
        raise ValueError("Missing episode state")
    return seen[0]


def trace(tok, texts, block, net):
    keys = {}
    tokens = {}
    for indices, seq in run.reader.batches(tok, texts):
        h = endpoint(block, net, seq)
        for i, t, v in zip(indices, seq, h, strict=True):
            keys[i] = v
            tokens[i] = t.numpy()
    return torch.stack([keys[i] for i in range(len(texts))]), [
        tokens[i] for i in range(len(texts))
    ]


def boundary(tok, prefix, seq):
    ids = tok(str(prefix), return_tensors="pt").input_ids[0]
    n = min(len(ids), len(seq))
    changes = (ids[:n] != seq[:n]).nonzero()
    keep = int(changes[0, 0]) if len(changes) else n
    if keep < 2 or keep >= len(seq) or len(ids) - keep > 2:
        raise ValueError("Unexpected query boundary")
    return keep, len(ids) - keep


def intervention(net, block, ids, keys, value, active, labels, *, writer=None):
    batch = ids.shape[0]
    all_ids = ids.repeat(3, 1)
    seen = []

    def hook(module, args):
        h = args[0]
        if not torch.equal(h[:batch], h[batch : 2 * batch]) or not torch.equal(
            h[:batch], h[2 * batch :]
        ):
            raise ValueError("The three conditions received different hidden states")
        original = h[:batch]
        apply, writable = (core.apply_memory, active) if writer is None else writer
        joint, alpha = apply(original, keys, value, active)
        bad, rev = apply(original, keys.flip(1), value, active)
        if not torch.equal(alpha, -rev):
            raise ValueError("Non-antisymmetric memory")
        if not torch.equal(original[~writable], joint[~writable]) or not torch.equal(
            original[~writable], bad[~writable]
        ):
            raise ValueError("Inactive positions changed")
        seen.append(alpha)
        return (torch.cat((joint, original, bad)), *args[1:])

    with block.register_forward_pre_hook(hook):
        out = (
            net(input_ids=all_ids, use_cache=False, logits_to_keep=1)
            .logits[:, -1, labels]
            .reshape(3, batch, 2)
        )
    if len(seen) != 1 or not torch.isfinite(out).all():
        raise ArithmeticError("Nonfinite or absent read")
    return out, seen[0]


def attend(
    net,
    tok,
    name,
    text,
    labels,
    *,
    block_index=None,
    make_writer=None,
    linked_writer=None,
):
    if linked_writer is not None and make_writer is not None:
        raise ValueError("Choose one writer")
    links, prefixes = core.links(text)
    record_ids, idx = np.unique(links.ravel(), return_inverse=True)
    if len(record_ids) != 56:
        raise ValueError("Expected exactly two past errors per tool")
    idx = idx.reshape(links.shape)
    layers = net.model.language_model.layers
    index = len(layers) // 2 if block_index is None else block_index
    block = layers[index]
    value = (net.lm_head.weight[labels[0]] - net.lm_head.weight[labels[1]]).detach()
    clock = perf_counter()
    keys, records = trace(tok, text["records"][record_ids], block, net)
    if (keys.norm(dim=-1) <= 0).any() or not value.norm() > 0:
        raise ValueError("Degenerate memory")
    original = keys.clone()
    record_time = perf_counter() - clock
    groups = list(run.reader.batches(tok, text["direct"]))
    logits = np.empty((3, 224, 2), float)
    margins = {}
    tokens = {}
    counts = np.zeros((224, 2), dtype=np.int64)
    reviews = []
    total = 0.0
    for n, (rows, ids) in enumerate(groups):
        counts[rows] = [
            boundary(tok, prefixes[j], seq) for j, seq in zip(rows, ids, strict=True)
        ]
        active = torch.arange(ids.shape[-1])[None] < torch.from_numpy(counts[rows, :1])
        addresses = idx[rows].copy()
        writer = None if make_writer is None else make_writer(rows, ids, active)
        if linked_writer is not None:
            writer = linked_writer(rows, ids, active, keys[addresses].clone())
        start = perf_counter()
        out, margin = intervention(
            net, block, ids, keys[addresses], value, active, labels, writer=writer
        )
        total += perf_counter() - start
        logits[:, rows] = out.numpy()
        for j, seq, weights in zip(rows, ids, margin, strict=True):
            tokens[j] = seq.numpy()
            margins[j] = weights.numpy()
        if n in (0, len(groups) - 1):
            plain = net(
                input_ids=ids.repeat(3, 1), use_cache=False, logits_to_keep=1
            ).logits[:, -1, labels]
            if not torch.equal(out[1], plain[len(rows) : 2 * len(rows)]):
                raise ArithmeticError("No-write condition changed")
            # Exchange only the assignment. Keep the same stored episode tensor.
            addresses = addresses[:, ::-1].copy()
            switched, _ = intervention(
                net, block, ids, keys[addresses], value, active, labels, writer=writer
            )
            if not torch.equal(switched, out[[2, 1, 0]]):
                raise ArithmeticError("Swap failure")
            addresses = addresses[:, ::-1].copy()
            restored, _ = intervention(
                net, block, ids, keys[addresses], value, active, labels, writer=writer
            )
            if not torch.equal(restored, out):
                raise ArithmeticError("Failed correction")
            reviews.extend(rows)
        print("rows", len(rows), "tokens", ids.shape[1], flush=True)
    if not torch.equal(keys, original):
        raise ValueError("Episode store was modified")
    lengths = [len(tokens[i]) for i in range(224)]
    alpha = np.concatenate([margins[i] for i in range(224)])
    if not np.isfinite(alpha).all() or not abs(alpha).max() > 0:
        raise ValueError("Inactive adapter")
    meta = {
        "blockIndex": index,
        "depth": len(layers),
        "scale": 0.05,
        "audited": reviews,
        "restored": 0,
        "recordSeconds": record_time,
        "threeArmSeconds": total,
        "keyBytes": keys.numel() * keys.element_size(),
        "axes": "logits=[two-slot read,no write,swapped read],direct question,choice. links index into keys. margins and tokens concatenate in display order.",
    }
    return meta, {
        "logits": logits,
        "lengths": np.array(lengths),
        "counts": counts,
        "margins": alpha,
        "tokens": np.concatenate([tokens[i] for i in range(224)]),
        "recordTokens": np.concatenate(records),
        "recordLengths": np.array(list(map(len, records))),
        "recordIds": record_ids,
        "links": idx,
        "keys": keys.numpy(),
        "value": value.numpy(),
    }


if __name__ == "__main__":
    run.cli("attention", attend)

"""Compare full tokens with branches from frozen causal prefix state."""

import argparse
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as reader
import torch

io = reader.io
REG = "595d2af9cd5203d013a9e1c2f9e103cf9436162b"
SOURCE = "6677c60d7d7f75b0863600fdce7ce672b0619aeddc8a4163f25d743771334745"
RUN = {"qwen": 5866, "gemma": 5867}


def tokens(tok, s):
    return tok(str(s), return_tensors="pt").input_ids


def split(tok, prompt, query):
    prefix = tokens(tok, prompt)
    full = tokens(tok, str(prompt) + str(query))
    n = prefix.shape[-1]
    if not torch.equal(full[:, :n], prefix) or n >= full.shape[-1]:
        raise ValueError("Prefix is not a complete initial token sequence")
    return prefix, full[:, n:], full


def tensors(cache):
    out = {}
    for i, layer in enumerate(cache.layers):
        for name in ("keys", "values", "conv_states", "recurrent_states"):
            value = getattr(layer, name, None)
            entries = (
                value.items()
                if isinstance(value, dict)
                else enumerate(value if isinstance(value, (list, tuple)) else (value,))
            )
            for j, t in entries:
                if isinstance(t, torch.Tensor):
                    out[i, name, j] = t
    return out


def clone(cache):
    new = deepcopy(cache)
    a = tensors(cache)
    b = tensors(new)
    if (
        not a
        or a.keys() != b.keys()
        or any(
            a[k].data_ptr() == b[k].data_ptr() or not torch.equal(a[k], b[k]) for k in a
        )
    ):
        raise ValueError("Cache clone lost tensor contents or shared storage")
    return new


def inspect(cache, n, name, layers):
    if cache.get_seq_length() != n:
        raise ValueError("Bad token count")
    items = tensors(cache)
    sizes = []
    for i, layer in enumerate(layers):
        shared = getattr(getattr(layer, "self_attn", None), "is_kv_shared_layer", False)
        if shared:
            if any(k[0] == i for k in items):
                raise ValueError("Extra shared state")
            continue
        fields = (
            ("conv_states", "recurrent_states")
            if hasattr(layer, "linear_attn")
            else ("keys", "values")
        )
        for field in fields:
            v = items[i, field, 0]
            if not torch.isfinite(v).all() or not v.numel():
                raise ValueError("Invalid tensor")
            if field in ("keys", "values") and v.shape[-2] != n:
                raise ValueError("Wrong context length")
        sizes.append(
            [
                i,
                int(fields[0] != "keys"),
                *(
                    items[i, f, 0].numel() * items[i, f, 0].element_size()
                    for f in fields
                ),
            ]
        )
    if name == "qwen" and sum(s[1] for s in sizes) != 18:
        raise ValueError("Missing hybrid layers")
    if name == "gemma" and len(sizes) >= len(layers):
        raise ValueError("Missing shared layers")
    return np.array(sizes)


def step(net, seq, labels, cache=None, save=False, audit=False):
    layers = net.model.language_model.layers
    last = []
    shared = []
    per = []
    prefix = 0 if cache is None else cache.get_seq_length()
    size = seq.size(-1)

    def head(module, args):
        last.append(args[0][:, -1].clone())

    def share(module, args, kw):
        key, value = kw["shared_kv_states"][module.layer_type]
        if key.size(-2) != prefix + size or value.size(-2) != prefix + size:
            raise ValueError("Incomplete KV sharing")
        shared.append(module.layer_idx)

    def per_layer(module, args, kw):
        if args[1] is None or args[1].size(1) != size:
            raise ValueError("Missing per-layer input")
        pos = kw["position_ids"]
        if not torch.equal(pos[0], torch.arange(prefix, prefix + size)):
            raise ValueError("Wrong positions")
        per.append(args[1].shape[-1])

    with ExitStack() as stack:
        stack.enter_context(net.lm_head.register_forward_pre_hook(head))
        if audit:
            for layer in layers:
                stack.enter_context(
                    layer.register_forward_pre_hook(per_layer, with_kwargs=True)
                )
                if layer.self_attn.is_kv_shared_layer:
                    stack.enter_context(
                        layer.self_attn.register_forward_pre_hook(
                            share, with_kwargs=True
                        )
                    )
        out = net(
            input_ids=seq, past_key_values=cache, use_cache=save, logits_to_keep=1
        )
    logits = out.logits[0, -1, labels].clone()
    if audit and (
        len(shared) != sum(x.self_attn.is_kv_shared_layer for x in layers)
        or len(per) != len(layers)
    ):
        raise RuntimeError("Incomplete branch coverage")
    if not torch.isfinite(logits).all() or not torch.isfinite(last[0]).all():
        raise ArithmeticError("Nonfinite output")
    return (
        logits.numpy(),
        last[0][0].numpy(),
        out.past_key_values,
        [len(shared), len(per)],
    )


def restore(net, cache, seq, labels, gemma):
    start = perf_counter()
    branch = clone(cache)
    copy_time = perf_counter() - start
    y, h, final, usage = step(net, seq, labels, branch, True, gemma)
    n = cache.get_seq_length()
    if final.get_seq_length() != n + seq.size(1):
        raise ValueError("Missing continuation")
    a, b = tensors(cache), tensors(final)
    for k in a:
        if k[1] in ("keys", "values") and not torch.equal(a[k], b[k][..., :n, :]):
            raise ValueError("Modified historical tokens")
    changed = [
        sum(not torch.equal(a[k], b[k]) for k in a if k[1] == label)
        for label in ("conv_states", "recurrent_states")
    ]
    if not gemma and changed != [18, 18]:
        raise ValueError(f"Recurrent update {changed}")
    return y, h, usage + changed, copy_time


@torch.no_grad()
def run(name, model, data, out):
    torch.set_num_threads(4)
    x = io.load(data, SOURCE)
    dest = out / f"rtm-autoresearch-{RUN[name]}-prefix-cache-{name}.json"
    out.mkdir(exist_ok=True, parents=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, revision, mapped = reader.reader(name, model, out)
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Frozen only")
    labels = reader.alternatives(tok)[0]
    layers = net.model.language_model.layers
    before = reader.ordinary(net, tok)
    versions = [p._version for p in net.parameters()]
    gemma = name == "gemma"
    times = {
        k: 0.0
        for k in ("prefix", "full", "suffixWithCopy", "copy", "restore", "noTable")
    }
    sizes = []
    outputs = []
    counts = []
    usage = []
    texts = []
    repeated = []
    bare = []
    for i in range(2):
        for j in range(4):
            start = perf_counter()
            bare.append(step(net, tokens(tok, x["query"][i, j]), labels)[0])
            times["noTable"] += perf_counter() - start
        for d in range(2):
            text = x["prefix"][i, d]
            ids = tokens(tok, text)
            start = perf_counter()
            _, _, cache, _ = step(net, ids, labels, save=True)
            times["prefix"] += perf_counter() - start
            if d == 0:
                original = cache
            sizes.append(inspect(cache, ids.size(1), name, layers))
            snapshot = {k: v.clone() for k, v in tensors(cache).items()}
            for j in range(4):
                p, q, full = split(tok, text, x["query"][i, j])
                counts.append([p.numel(), q.numel()])
                texts.extend(full[0].tolist())
                start = perf_counter()
                y, h, _, _ = step(net, full, labels)
                times["full"] += perf_counter() - start
                start = perf_counter()
                z, g, u, c = restore(net, cache, q, labels, gemma)
                times["suffixWithCopy"] += perf_counter() - start
                times["copy"] += c
                outputs.append((y, h, z, g))
                usage.append(u)
                print(
                    "rows",
                    1,
                    "full",
                    full.numel(),
                    "suffix",
                    q.numel(),
                    "error",
                    abs(y - z).max(),
                    flush=True,
                )
            if any(not torch.equal(v, snapshot[k]) for k, v in tensors(cache).items()):
                raise ValueError("Prefix leak")
        for j in range(4):
            _, q, _ = split(tok, x["prefix"][i, 0], x["query"][i, j])
            start = perf_counter()
            z, g, _, _ = restore(net, original, q, labels, gemma)
            times["restore"] += perf_counter() - start
            ref = outputs[i * 8 + j]
            repeated.append(np.array_equal(z, ref[2]) and np.array_equal(g, ref[3]))
    y, h, z, g = (np.stack(a) for a in zip(*outputs, strict=True))
    rel = np.linalg.norm(h.astype(float) - g, axis=-1) / np.linalg.norm(
        h.astype(float), axis=-1
    )
    err = np.max(abs(y - z), axis=-1)
    changed = y.argmax(1) != z.argmax(1)
    after = reader.ordinary(net, tok)
    if (
        len(after) != 6
        or not torch.isfinite(after).all()
        or versions != [p._version for p in net.parameters()]
    ):
        raise ValueError("Unexpected checkpoint")
    match = torch.equal(after, before)
    success = bool(
        err.max() <= 0.001
        and rel.max() <= 0.0002
        and all(repeated)
        and match
        and not changed.any()
    )
    io.save(
        dest,
        {
            "run": RUN[name],
            "registration": REG,
            "name": name,
            "source": SOURCE,
            "revision": revision,
            "mapped": mapped,
            "labels": labels,
            "ordinary": [6, float((before - after).abs().max())],
            "pass": success,
            "maxError": float(err.max()),
            "maxRelative": float(rel.max()),
            "seconds": times,
            "axes": "tool,direction,question flattened. sizes = prefix,layer,[index,linear,first bytes,second bytes]. usage = sharedKV,layer inputs,conv,recurrent",
        },
        {
            "full": y,
            "cached": z,
            "hidden": h,
            "splitHidden": g,
            "error": err,
            "relative": rel,
            "changed": changed,
            "restored": np.array(repeated),
            "sizes": np.stack(sizes),
            "counts": np.array(counts),
            "tokens": np.array(texts),
            "usage": np.array(usage),
            "bare": np.stack(bare),
        },
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=RUN)
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))

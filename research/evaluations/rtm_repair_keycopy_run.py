"""R7400–01. Route the selected object's token states into a reserved slot before a question."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_keycopy_data as src
import torch
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def encode(tok, objects, language, suffix):
    def part(t, first=False):
        return list(tok(str(t), add_special_tokens=first).input_ids)

    tags = []
    for t in (" ", "?", "1", "2"):
        v = part(t)
        if len(v) != 1 or tok.decode(v) != t:
            raise ValueError(f"Need one reversible token for {t!r}")
        tags.append(v[0])
    if len(set(tags)) != 4:
        raise ValueError("Indistinct keys")
    prompts, locations = [], []
    for (a, b), lang, question in zip(objects, language, suffix, strict=True):
        left = part("1. ", True)
        x, y = part(a), part(b)
        mid = part("\n2. ")
        right = part("\n선택한 물건: " if lang else "\nSelected item: ")
        prefix = left + x + mid + y + right
        width = max(len(x), len(y))
        if min(len(x), len(y)) < 1:
            raise ValueError("Missing object name")
        locations.append(
            [
                len(left),
                len(x),
                len(left) + len(x) + len(mid),
                len(y),
                len(prefix) + width,
            ]
        )
        prompts.append(prefix + [tags[0]] * (width - 1) + [tags[1]] + part(question))
    return prompts, np.asarray(locations), np.asarray(tags)


def mapping(loc, key, length):
    if key not in (0, 1) or loc.shape[1] != 5:
        raise ValueError("Invalid object index")
    a, n, b, k, end = loc.T
    if not (
        (a >= 0)
        & (a + n <= b)
        & (n >= 1)
        & (k >= 1)
        & (b + k <= end - np.maximum(n, k))
        & (end < length)
    ).all():
        raise ValueError("Overlapping or missing span")
    start, size = (a, n) if not key else (b, k)
    row, col = np.nonzero(np.arange(size.max())[None, :] < size[:, None])
    return row, start[row] + col, end[row] - size[row] + col


def copy_states(h, rcd, scale):
    if h.dtype != torch.float32 or scale not in (0.5, 1.0, 1.5):
        raise ValueError("Unexpected marker intervention")
    r, c, d = rcd
    source = h[r, c]
    old = h[r, d]
    diff = source - old
    updated = h.clone()
    updated[r, d] = source if scale == 1 else old + scale * diff
    change = updated[r, d] - old
    err = (change - scale * diff).abs().amax(1) / (
        1 + source.abs().amax(1) + old.abs().amax(1)
    )
    trace = torch.stack((diff.norm(dim=1), change.norm(dim=1), err), 1)
    return updated, trace


def forward(net, x, ids, block, rcd, scale):
    storage = {}

    def edit(module, args):
        if storage:
            raise ValueError("Duplicate intervention")
        if args[0].shape[:2] != x.shape:
            raise ValueError("Sliced marker sequence")
        updated, storage["trace"] = copy_states(args[0], rcd, scale)
        return (updated, *args[1:])

    def last(module, args):
        storage["final"] = args[0][:, -1].float().clone()

    with ExitStack() as stack:
        if block is not None:
            stack.enter_context(block.register_forward_pre_hook(edit))
        elif rcd is None:
            stack.enter_context(net.lm_head.register_forward_pre_hook(last))
        logits = (
            net(input_ids=x, use_cache=False, logits_to_keep=1)
            .logits[:, -1, ids]
            .float()
        )
    if block is not None and "trace" not in storage:
        raise ValueError("Missed intervention")
    return logits, storage


def stage(i):
    if not 3 <= i < 23:
        raise ValueError("Unexpected stage")
    code = i - 3 if i < 21 else (15 if i == 21 else 14)
    return code // 6, (0.5, 1.0, 1.5)[(code // 2) % 3], code % 2


@torch.no_grad()
def capture(net, tok, ids, device, objects, language, suffix):
    prompts, loc, tags = encode(tok, objects, language, suffix)
    if len(prompts) != 320:
        raise ValueError("Unexpected panel")
    model = net.model.language_model
    n = len(model.layers)
    shared = getattr(model, "first_kv_shared_layer_idx", n)
    levels = [1, n // 4, min(n // 2, shared - 1)]
    if not 0 < levels[0] < levels[1] < levels[2] < shared:
        raise ValueError("Unusable layers")
    batches_cpu = list(batches(prompts))
    width = net.lm_head.weight.shape[1]
    logits = np.empty((25, 320, 2), np.float32)
    hidden = np.empty((320, width), np.float32)
    checks = np.zeros((25, 320, 3), np.float32)
    width_tokens = max(map(len, prompts))
    inputs = np.full((5, 320, width_tokens), -1, dtype=np.int64)
    for i in range(25):
        block, scale = None, None
        key = None
        if i in (1, 2, 23, 24):
            key = int(i in (2, 24))
        elif i:
            level, scale, key = stage(i)
            block = model.layers[levels[level]]
        for ix, seq in batches_cpu:
            x = seq.clone()
            rcd = None
            if key is not None:
                r, c, d = mapping(loc[ix], key, x.shape[1])
                rcd = tuple(torch.as_tensor(v, device=device) for v in (r, c, d))
                if i in (1, 2):
                    x[r, d] = seq[r, c]
                if i >= 23:
                    x[np.arange(len(ix)), loc[ix, -1] - 1] = int(tags[2 + key])
            if block is None:
                inputs[i if i <= 2 else i - 20, ix, : x.shape[1]] = x.numpy()
            out, storage = forward(net, x.to(device), ids, block, rcd, scale)
            logits[i, ix] = out.cpu().numpy()
            if not i:
                hidden[ix] = storage["final"].cpu().numpy()
            if block is not None:
                trace = storage["trace"].cpu().numpy()
                np.maximum.at(checks[i], ix[r], trace)
        print("prompt", i, flush=True)
    return {
        "logits": logits,
        "hidden": hidden,
        "checks": checks,
        "inputs": inputs,
        "levels": np.array(levels),
        "shared": np.array(shared),
        "loc": loc,
        "tags": tags,
        "tokens": np.array(list(map(len, prompts))),
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    return run_pair(src, 7399, name, path, root, out, device)


@torch.no_grad()
def run_pair(src, data_id, name, path, root, out, device):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = data_id + 1 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[data_id])
    prior = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(prior, src.PINS[6899 + j])
    info = json.loads(prior.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != info["revision"]
        or ids != info["ids"]
    ):
        raise ValueError("Unexpected model")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    before = general(net, tok, device, d["general"])
    raw = capture(net, tok, ids, device, d["objects"], d["language"], d["suffix"])
    after = general(net, tok, device, d["general"])
    raw.update(
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed model or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (data_id, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": {"paired": 25 * 320, "ordinary": 48},
            "forwardTokens": {
                "paired": 25 * int(raw["tokens"].sum()),
                "ordinary": 2 * sum(len(tok(str(t)).input_ids) for t in d["general"]),
            },
            "layout": "0 neutral, 1/2 name, 3..20 by layer, scale, key. 21/22 repeat 18/17. 23/24 explicit numbers. Stored token IDs (pad -1) and peak source difference, displacement and normalized errors per prompt. Hidden is the final pre-head neutral state.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

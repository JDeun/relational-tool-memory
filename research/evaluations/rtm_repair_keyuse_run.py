"""R7391–92. Inject a calibrated number at one pre-question position."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_keyuse_data as src
import torch
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def encode(tok, prefix, suffix):
    tags = []
    for text in ("?", "1", "2"):
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) != 1 or tok.decode(ids) != text:
            raise ValueError("Need a reversible, single-token key")
        tags.append(ids[0])
    if len(set(tags)) != 3:
        raise ValueError("Repeated key")
    prompts = []
    loc = []
    for start, end in zip(prefix, suffix, strict=True):
        left = tok(str(start), add_special_tokens=True).input_ids
        right = tok(str(end), add_special_tokens=False).input_ids
        if len(right) < 2 or len(left) < 2:
            raise ValueError("Missing task")
        loc.append(len(left))
        prompts.append(left + [tags[0]] + right)
    return prompts, np.array(loc), np.array(tags)


def insert(h, loc, offset):
    if (
        h.ndim != 3
        or h.dtype != torch.float32
        or loc.shape != (len(h),)
        or offset.shape != (h.shape[2],)
    ):
        raise ValueError("Invalid marker write")
    out = h.clone()
    out[torch.arange(len(h), device=h.device), loc] += offset
    return out


def forward(net, x, at, blocks, ids, edit=None, observe=False, full_sequence=False):
    states = {}

    def hook(i):
        def intercept(module, args):
            h = args[0]
            if h.shape[:2] != x.shape:
                raise ValueError("Cannot inspect a sliced marker sequence")
            if i in states:
                raise ValueError("Repeated block")
            states[i] = h[torch.arange(len(h), device=x.device), at].clone()
            if edit is not None and edit[0] == i:
                return (insert(h, at, edit[1]), *args[1:])
            return None

        return intercept

    def last(module, args):
        states["final"] = args[0][:, -1].float().clone()

    with ExitStack() as stack:
        for i, block in enumerate(blocks):
            if observe or (edit is not None and edit[0] == i):
                stack.enter_context(block.register_forward_pre_hook(hook(i)))
        if observe:
            stack.enter_context(net.lm_head.register_forward_pre_hook(last))
        # A tensor requests one output position without pruning Gemma's shared blocks.
        keep = torch.tensor([x.shape[1] - 1], device=x.device) if full_sequence else 1
        logits = (
            net(input_ids=x, use_cache=False, logits_to_keep=keep)
            .logits[:, -1, ids]
            .float()
        )
    if edit is not None and edit[0] not in states:
        raise ValueError("Missed intervention")
    return logits, states


def stage(i):
    if not 3 <= i < 23:
        raise ValueError("Unexpected stage")
    code = i - 3 if i < 21 else (15 if i == 21 else 14)
    return code // 6, (0.5, 1.0, 2.0)[(code // 2) % 3], code % 2


@torch.no_grad()
def capture(net, tok, ids, device, prefix, suffix):
    prompts, loc, tags = encode(tok, prefix, suffix)
    if len(prompts) != 320:
        raise ValueError("Unexpected panel")
    model = net.model.language_model
    levels = [1, len(model.layers) // 4, len(model.layers) // 2]
    blocks = [model.layers[i] for i in levels]
    shared = getattr(model, "first_kv_shared_layer_idx", len(model.layers))
    full_sequence = levels[-1] >= shared
    batches_cpu = list(batches(prompts))
    width = net.lm_head.weight.shape[1]
    logits = np.empty((23, 320, 2), np.float32)
    hidden = np.empty((320, width), np.float32)
    cal = np.empty((3, 3, 64, width), np.float32)
    basis = None
    for i in range(23):
        if i == 3:
            vectors = (cal[1:].astype(float) - cal[0]).mean(2).astype(np.float32)
            basis = torch.as_tensor(vectors, device=device)
        edit = None
        if i >= 3:
            block, factor, key = stage(i)
            edit = (block, basis[key, block] * factor)
        for ix, seq in batches_cpu:
            x = seq.to(device).clone()
            at = torch.as_tensor(loc[ix], device=device)
            if i < 3:
                x[torch.arange(len(x), device=device), at] = int(tags[i])
            out, cache = forward(net, x, at, blocks, ids, edit, i < 3, full_sequence)
            logits[i, ix] = out.cpu().numpy()
            if i == 0:
                hidden[ix] = cache["final"].cpu().numpy()
            if i < 3 and np.any(ix < 64):
                take = ix < 64
                for b in range(3):
                    cal[i, b, ix[take]] = cache[b].cpu().numpy()[take]
        print("prompt", i, flush=True)
    return {
        "logits": logits,
        "hidden": hidden,
        "cal": cal,
        "vectors": vectors,
        "levels": np.array(levels),
        "loc": loc,
        "tags": tags,
        "tokens": np.array(list(map(len, prompts))),
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7391 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7390])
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
    raw = capture(net, tok, ids, device, d["prefix"], d["suffix"])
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
            "sources": [src.PINS[k] for k in (7390, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": {"paired": 23 * 320, "ordinary": 48},
            "forwardTokens": {
                "paired": 23 * int(raw["tokens"].sum()),
                "ordinary": 2 * sum(len(tok(str(t)).input_ids) for t in d["general"]),
            },
            "layout": "0 neutral, 1/2 explicit, 3..20 by layer, scale, key. 21/22 repeat 18/17. Calibration tensor [input tag,layer,first 64 rows,width]. Hidden is the final pre-head neutral state.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

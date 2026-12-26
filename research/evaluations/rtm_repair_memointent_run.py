"""R7787/88. Causal, request-local intervention at an intermediate residual stream."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memointent_data as src
import torch
from rtm_repair_memolearn_run import pad
from rtm_repair_tagbank_run import batches, write_block


def prompts(texts):
    if texts.shape != (64, 2, 4):
        raise ValueError("Wrong text layout")
    bank = [
        src.sentence(t, lang)
        for item in texts
        for lang, row in enumerate(item)
        for t in row
    ]
    joined = [
        src.question(row[:2][:: 1 - 2 * rev], q, lang)
        for item in texts
        for lang, row in enumerate(item)
        for q in row[2:]
        for rev in range(2)
    ]
    return bank, joined


def directions(x):
    if x.ndim != 4 or x.shape[2] != 4:
        raise ValueError("Need two keys and two independently evaluated requests")
    return x[:, :, 2:] - x[:, :, :2].mean(2, keepdim=True)


def write(h, d):
    if d.shape != h[:, -1].shape or d.dtype != h.dtype:
        raise ValueError("Mismatched edit")
    y = h.clone()
    u = d / d.norm(dim=1, keepdim=True).clamp_min(1e-20)
    y[:, -1] += 0.1 * h[:, -1].norm(dim=1, keepdim=True) * u
    return y


def forward(net, block, x, change=None, encode=False):
    bag = {}

    def edit(m, args):
        h = args[0]
        if "mid" in bag or h.shape[:2] != x.shape or h.dtype != torch.float32:
            raise ValueError("Invalid hook")
        bag["mid"] = h[:, -1].clone()
        if change is None:
            return None
        y = write(h, change)
        bag["ratio"] = (y[:, -1] - h[:, -1]).norm(dim=1) / h[:, -1].norm(dim=1)
        return (y, *args[1:])

    def read(m, args):
        if "final" in bag:
            raise ValueError("Repeated head")
        bag["final"] = args[0][:, -1].clone()

    with ExitStack() as stack:
        stack.enter_context(block.register_forward_pre_hook(edit))
        if encode:
            stack.enter_context(net.lm_head.register_forward_pre_hook(read))
        output = net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]
    if "mid" not in bag or (encode and "final" not in bag):
        raise ValueError("Missing state")
    return bag, output


def raw_logits(net, x):
    return net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, -1]


def controls(net, block, general, device, delta):
    if len(general) != 24:
        raise ValueError("Expected 24 general prompts")
    group = []
    for j, line in enumerate(general):
        x = torch.tensor([line], device=device)
        # Off before and after a deliberately unrelated write. Disable all hooks.
        base = raw_logits(net, x)
        _, forced = forward(net, block, x, delta[j : j + 1])
        end = raw_logits(net, x)
        a, b = base.double().log_softmax(-1), forced.double().log_softmax(-1)
        group.append(
            torch.stack(
                [
                    (base - end).abs().max(),
                    (a.exp() * (a - b)).sum(),
                    base.argmax(),
                    forced.argmax(),
                ]
            )
            .cpu()
            .numpy()
        )
    return np.asarray(group)


@torch.no_grad()
def capture(net, tok, ids, d, device):
    block_index = write_block(net.model.language_model)
    block = net.model.language_model.layers[block_index]

    def tokenize(texts):
        return [list(tok(str(s), add_special_tokens=True).input_ids) for s in texts]

    bank, questions = map(tokenize, prompts(d["texts"]))
    data = {}
    for key, lines in (("bank", bank), ("query", questions)):
        data[key + "Tokens"], data[key + "Length"] = pad(lines)
    summaries = {}
    for idx, x in batches(bank):
        rec, _ = forward(net, block, x.to(device), encode=True)
        for k, h in rec.items():
            if k not in summaries:
                summaries[k] = h.new_empty((len(bank), h.shape[-1]))
            summaries[k][idx] = h
    for k, h in summaries.items():
        data[k] = h.view(64, 2, 4, -1).cpu().numpy()
    delta = directions(summaries["mid"].view(64, 2, 4, -1)).reshape(256, -1)
    print("encoded", len(bank), block_index, flush=True)
    z = np.empty((len(questions), 3, 2), np.float32)
    ratio = np.empty((len(questions), 2), np.float32)
    speed = []
    for seq, (idx, x) in enumerate(batches(questions)):
        steps = delta[idx // 2]
        x = x.to(device)
        duration = np.zeros(3)
        for j in np.roll(np.arange(3), seq % 3):
            if x.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            if j == 1:
                logits = raw_logits(net, x)
            else:
                record, logits = forward(net, block, x, steps if j == 0 else -steps)
            if x.is_cuda:
                torch.cuda.synchronize()
            duration[j] = perf_counter() - start
            if j != 1:
                ratio[idx, j // 2] = record["ratio"].cpu().numpy()
            z[idx, j] = logits[:, ids].cpu().numpy()
        speed.append([len(idx), x.size(1), *duration])
        if seq % 25 == 0:
            print("batch", seq, flush=True)
    data.update(
        logits=z.reshape(64, 2, 2, 2, 3, 2),
        size=ratio,
        block=np.asarray(block_index),
        times=np.asarray(speed),
    )
    data["control"] = controls(
        net, block, tokenize(d["general"]), device, delta[::10][:24]
    )
    np.testing.assert_array_equal(data["control"][:, 0], 0)
    if not np.all((np.abs(ratio - 0.1) < 1e-5) | (ratio == 0)):
        raise ValueError("Bad edit ratio")
    return data


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7787 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7786])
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
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, ids, d, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7786, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Mid and final are per isolated phrase. Logits by item, language, request, order, write (positive, disabled, negative), answer token. General controls are off error, KL, original and forced top token. Times in seconds per batch, after row count and token length.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

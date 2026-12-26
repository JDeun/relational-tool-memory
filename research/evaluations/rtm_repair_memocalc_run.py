"""R7823/24. Learn from older observations only, intervene on a frozen final block."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memocalc_data as src
import rtm_repair_memolearn_layer as layer
import torch
from rtm_repair_memolearn_run import collect, pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_tagbank_run import batches
from torch.nn import functional as F

PATHS = ("internal", "external", "direct")


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return perf_counter()


def to_key(x, device):
    if x.shape[-1] != 19:
        raise ValueError("Need 19 features")
    return torch.as_tensor(x.reshape(-1, 19), device=device, dtype=torch.float32) / 32


def tokenize(tok, lines):
    return [list(tok(str(line), add_special_tokens=True).input_ids) for line in lines]


def fit(tail, rec, key, target, path):
    if key.shape != (480, 19) or target.shape != (480,) or path not in PATHS:
        raise ValueError("Unexpected training data")
    torch.manual_seed(782201)
    net = (layer.Direct(19) if path == "direct" else layer.Adapter(19, tail.width)).to(
        key.device
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.01, weight_decay=0.01, foreach=False)
    losses = []
    with torch.enable_grad():
        for _ in range(80):
            opt.zero_grad(set_to_none=True)
            logits, _ = layer.response(net, tail, rec, key, path)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
    return net.eval().requires_grad_(False), torch.stack(losses)


def train(tail, tok, device, text, features, target):
    start = clock(device)
    lines = tokenize(tok, text)
    rec, err = collect(tail, device, lines)
    duration = clock(device) - start
    key = to_key(features, device)
    t = torch.as_tensor(target, dtype=torch.long, device=device)
    models, arrays = {}, {}
    losses, times, params = [], [], []
    for path in PATHS:
        start = clock(device)
        model, curve = fit(tail, rec, key, t, path)
        times.append(clock(device) - start)
        params.append(sum(v.numel() for v in model.parameters()))
        models[path] = model
        losses.append(curve.cpu().numpy())
        for name, value in model.state_dict().items():
            arrays[path + "_" + name.replace(".", "_")] = value.cpu().numpy()
        print("trained", path, flush=True)
    tokens, lengths = pad(lines)
    return models, dict(
        **arrays,
        params=np.array(params),
        loss=np.stack(losses),
        trainError=err,
        trainTime=np.array(times),
        trainBaseTime=np.array(duration),
        trainTokens=tokens,
        trainLength=lengths,
    )


def measure(tail, rec, models, key, device):
    scores, times = [], []
    for path in PATHS:
        start = clock(device)
        result, write = layer.response(models[path], tail, rec, key, path)
        times.append(clock(device) - start)
        if path == "internal":
            delta = write
        scores.append(result)
    scores.append(rec["logits"])
    for lo, hi in [(10, 19), (0, 10)]:
        limited = key.clone()
        limited[:, lo:hi] = 0
        scores.append(
            layer.response(models["internal"], tail, rec, limited, "internal")[0]
        )
    return torch.stack(scores, 1), delta, np.array(times)


def general(tail, tok, device, model, key, lines, initial):
    after, err = collect(tail, device, lines)
    _changed, step = layer.response(model, tail, after, key, "internal")

    def full(state):
        v = tail.head(state)
        return (
            (tail.cap * (v / tail.cap).tanh() if tail.cap else v)
            .double()
            .log_softmax(-1)
        )

    a, b = full(initial["final"]), full(after["final"])
    forced = full(tail.replay(after["h"] + step, after["skip"], after["aux"]))
    control = torch.stack(
        (
            (a - b).abs().amax(-1),
            (a.exp() * (a - forced)).sum(-1),
            a.argmax(-1),
            forced.argmax(-1),
        ),
        1,
    )
    return control.cpu().numpy(), err


@torch.no_grad()
def capture(tail, tok, d, device):
    general_lines = tokenize(tok, d["general"])
    base, base_err = collect(tail, device, general_lines)
    models, raw = train(
        tail, tok, device, d["trainText"], d["trainKey"], d["trainTarget"]
    )
    lines = tokenize(tok, d["testText"].ravel())
    keys = to_key(d["testKey"], device)
    if len(lines) != 1024 or len(keys) != 1024:
        raise ValueError("Changed evaluation layout")
    start = clock(device)
    rec, err = collect(tail, device, lines)
    elapsed = clock(device) - start
    print("test records", len(lines), flush=True)
    scores, delta, times = measure(tail, rec, models, keys, device)
    # Apply each edit during an actual forward pass; keep the replay for controls.
    live = torch.empty_like(scores[:, 0])
    norms = delta.new_empty(len(lines))
    start = clock(device)
    for j, (rows, tokens) in enumerate(batches(lines)):
        y, norm = tail.live(tokens.to(device), delta[rows])
        live[rows] = y
        norms[rows] = norm
        if j % 50 == 0:
            print("live", j, flush=True)
    full = clock(device) - start
    live_error = (live - scores[:, 0]).abs().amax(-1)
    if live_error.max() > 0.003:
        raise ValueError("Live pass did not match")
    # Fresh reconstruction of the prompt and numeric representation from
    # the corrected F ledger. Compare with clean J for both versions and orders.
    repaired = tokenize(tok, d["repairedText"])
    new, repair_err = collect(tail, device, repaired)
    restored, _ = layer.response(
        models["internal"], tail, new, to_key(d["repairedKey"], device), "internal"
    )
    expected = scores.reshape(64, 2, 4, 2, 6, 2)[:, :, 2, :, 0].reshape(-1, 2)
    restore = (expected - restored).abs().amax(-1)
    if restore.max() > 0.003:
        raise ValueError("Failed evidence rebuild")
    control, last_err = general(
        tail,
        tok,
        device,
        models["internal"],
        keys[::16][: len(general_lines)],
        general_lines,
        base,
    )
    tokens, lengths = pad(lines)
    raw.update(
        testTokens=tokens,
        testLength=lengths,
        logits=scores.cpu().numpy().reshape(64, 2, 4, 2, 6, 2),
        live=live.cpu().numpy().reshape(64, 2, 4, 2, 2),
        liveError=live_error.cpu().numpy(),
        writeNorm=norms.cpu().numpy(),
        restored=restored.cpu().numpy(),
        restoreError=restore.cpu().numpy(),
        control=control,
        testTime=times,
        baseTime=np.array(elapsed),
        liveTime=np.array(full),
        replayError=np.concatenate([err, base_err, last_err, repair_err]),
    )
    print("verified", live_error.max().item(), restore.max().item(), flush=True)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7823 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7822])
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
    raw = capture(Tail(net, ids), tok, d, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7822, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Test logits by tool, version, H/P/J/F, display, path (internal, external, direct, disabled, individual only, relation only), answer. Internal also recorded by live full passes. General control columns disabled error, forced KL, original top, forced top. Times for train, readout and shared forward passes are seconds.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

"""R7883/84. Extend the learned gate and verify live, bounded decoder interventions."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoprecise_data as src
import rtm_repair_memoprecise_layer as layer
import torch
from rtm_repair_memolearn_run import collect, pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_tagbank_run import batches

PATHS = layer.PATHS


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return perf_counter()


def to_key(x, device):
    if x.shape[-1] != 57:
        raise ValueError("Need 57 features")
    return torch.as_tensor(x.reshape(-1, 3, 57), device=device, dtype=torch.float32)


def tokenize(tok, lines):
    return [list(tok(str(line), add_special_tokens=True).input_ids) for line in lines]


def train(tail, tok, device, text, features, target):
    start = clock(device)
    lines = tokenize(tok, text)
    rec, err = collect(tail, device, lines)
    duration = clock(device) - start
    key = to_key(features, device)
    t = torch.as_tensor(target, dtype=torch.float32, device=device)
    models, arrays = {}, {}
    losses, times, params = [], [], []
    for path in PATHS:
        start = clock(device)
        model, curve = layer.fit(tail, rec, key, t, path)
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
        result, write, gate = models[path](tail, rec, key)
        times.append(clock(device) - start)
        if path == "internal":
            delta = write
        scores.append(result)
        if path == "internal":
            weights = gate
    scores.append(rec["logits"])
    scores.extend(models["internal"](tail, rec, key, i)[0] for i in range(4))
    relative = (delta.abs() / layer.legacy.rms(rec["h"])).amax(1)
    if relative.max() > layer.LIMIT + 1e-6:
        raise ValueError("Exceeded write bound")
    return torch.stack(scores, 1), delta, np.array(times), weights, relative


def general(tail, tok, device, model, key, lines, initial):
    after, err = collect(tail, device, lines)
    _, step, _ = model(tail, after, key)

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
        tail, tok, device, d["trainText"], d["trainKey"], d["trainMass"]
    )
    lines = tokenize(tok, d["testText"].ravel())
    keys = to_key(d["testKey"], device)
    if len(lines) != 1024 or len(keys) != 1024:
        raise ValueError("Changed evaluation layout")
    start = clock(device)
    rec, err = collect(tail, device, lines)
    elapsed = clock(device) - start
    print("test records", len(lines), flush=True)
    scores, delta, times, gates, bound = measure(tail, rec, models, keys, device)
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
    # the corrected ledger. Compare with consistent evidence for both versions and orders.
    repaired = tokenize(tok, d["repairedText"])
    new, repair_err = collect(tail, device, repaired)
    restored, _, _ = models["internal"](tail, new, to_key(d["repairedKey"], device))
    expected = scores[:, 0].reshape(64, 2, 4, 2, 2)[:, :, [0, 3]].reshape(-1, 2)
    restore = (expected - restored).abs().amax(-1)
    if restore.max() > 0.003:
        raise ValueError("Failed evidence rebuild")
    late = tokenize(tok, d["repairedCheckText"])
    again, check_err = collect(tail, device, late)
    restored_check, _, _ = models["internal"](
        tail, again, to_key(d["repairedCheckKey"], device)
    )
    restore_check = (expected - restored_check).abs().amax(-1)
    if restore_check.max() > 0.003:
        raise ValueError("Failed check rebuild")
    control, last_err = general(
        tail,
        tok,
        device,
        models["internal"],
        keys[torch.arange(len(general_lines), device=device) * 10],
        general_lines,
        base,
    )
    diag_lines = tokenize(tok, d["diagText"])
    diag, diag_err = collect(tail, device, diag_lines)
    diag_scores, diag_step, _, _, _ = measure(
        tail, diag, models, to_key(d["diagKey"], device), device
    )
    diag_live = torch.empty_like(diag_scores[:, 0])
    for rows, idx in batches(diag_lines):
        diag_live[rows] = tail.live(idx.to(device), diag_step[rows])[0]
    torch.testing.assert_close(diag_live, diag_scores[:, 0], rtol=0, atol=0.003)
    raw.update(
        diagLogits=diag_scores.cpu().numpy(),
        diagLive=diag_live.cpu().numpy(),
        diagNorm=diag_step.norm(dim=1).cpu().numpy(),
    )
    tokens, lengths = pad(lines)
    raw.update(
        gate=gates.cpu().numpy().reshape(64, 2, 2, 2, 2, 3),
        restoredCheck=restored_check.cpu().numpy(),
        restoreCheckError=restore_check.cpu().numpy(),
        relative=bound.cpu().numpy(),
        testTokens=tokens,
        testLength=lengths,
        logits=scores.cpu().numpy().reshape(64, 2, 2, 2, 2, 13, 2),
        live=live.cpu().numpy().reshape(64, 2, 2, 2, 2, 2),
        liveError=live_error.cpu().numpy(),
        writeNorm=norms.cpu().numpy(),
        restored=restored.cpu().numpy(),
        restoreError=restore.cpu().numpy(),
        control=control,
        testTime=times,
        baseTime=np.array(elapsed),
        liveTime=np.array(full),
        replayError=np.concatenate(
            [err, base_err, last_err, repair_err, check_err, diag_err]
        ),
    )
    print(
        "verified",
        live_error.max().item(),
        restore.max().item(),
        restore_check.max().item(),
        flush=True,
    )
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7883 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7882])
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
            "sources": [src.PINS[k] for k in (7882, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Test logits by tool, time order, earlier and later observed versions, display, path (numeric internal, position, external, small direct, constant, previous, wide, transformation, disabled, original only, no position, no transformation, no original projection), answer. Internal also recorded by live full passes. General control columns disabled error, forced KL, original top, forced top. Times for train, readout and shared forward passes are seconds.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

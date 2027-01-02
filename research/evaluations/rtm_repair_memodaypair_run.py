"""R8384/85. Fit internal, external and direct readers without test outcomes."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypair_data as src
import rtm_repair_memodaypair_layer as layer
import rtm_repair_memomatrix_live as live
import torch
from rtm_repair_memomatrix_tail import MultiTail, days_ids

REVISIONS = (
    "dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68",
    "433813a669639fd7eaa83155828e9000ed357d53",
)


def clock(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return perf_counter()


def train(tail, rec, d, device):
    data = layer.dataset(d, device, True)
    nets, raw = {}, {}
    curves, times, counts = [], [], []
    for path in layer.PATHS:
        start = clock(device)
        net, curve = layer.fit(path, tail, rec, data)
        times.append(clock(device) - start)
        counts.append(sum(x.numel() for x in net.parameters()))
        nets[path] = net
        curves.append(curve.cpu().numpy())
        for key, v in net.state_dict().items():
            raw[path + "_" + key.replace(".", "_")] = v.cpu().numpy()
        print("trained", path, times[-1], float(curve[-64:].mean()), flush=True)
    if counts[0] != counts[1]:
        raise ValueError("Unequal adapters")
    raw.update(
        loss=np.stack(curves), trainTime=np.array(times), params=np.array(counts)
    )
    return nets, raw


def requests(data, idx):
    row = idx // 84
    branch = (idx // 4) % 21
    item = 4 + idx % 4
    return item - 2 + (row % 2) * 6, layer.inputs(data, row, branch, item)


def predict(tail, rec, nets, data):
    device = data[0].device
    idx = torch.arange(len(data[0]) * 84, device=device)
    all_logits, all_traces, times = [], [], []
    for arm in layer.ARMS:
        logits, traces = [], []
        start = clock(device)
        for rows in idx.split(512):
            prompt, args = requests(data, rows)
            sub = layer.pick(rec, prompt)
            if arm == "off":
                logits.append(sub["logits"])
                continue
            path = arm if arm in layer.PATHS else "internal"
            mode = "joint" if arm in layer.PATHS else arm
            out, _, trace = layer.response(nets[path], tail, sub, args, path, mode)
            logits.append(out)
            if arm in layer.PATHS:
                traces.append(trace)
        times.append(clock(device) - start)
        print("read", arm, times[-1], flush=True)
        all_logits.append(torch.cat(logits))
        if traces:
            all_traces.append(torch.cat(traces))
    n = len(data[0])
    return (
        torch.stack(all_logits, 1).reshape(n, 21, 4, 7, 4),
        torch.stack(all_traces, 1).reshape(n, 21, 4, 3, 30)[:, :, 0],
        np.array(times),
    )


def checks(tail, lines, rec, nets, data, logits, base):
    device = data[0].device
    # Exercise all sixteen two-answer branches across the prompt set.
    row = torch.arange(120, device=device)
    item = (row // 2) % 4
    idx = row * 84 + (5 + (row // 8) % 16) * 4 + item
    prompt, args = requests(data, idx)
    sub = layer.pick(rec, prompt)
    expected = logits.reshape(-1, 7, 4)[idx]
    values, norms = [], []
    for arm, path in enumerate(layer.PATHS[:2]):
        _, delta, _ = layer.response(nets[path], tail, sub, args, path)
        result, norm = live.validate(
            tail, lines, prompt, delta, expected[:, arm], external=arm == 1
        )
        values.append(result)
        norms.append(norm)
    # Overwrite a bad day in the raw receipt slot, recompute both snapshots.
    ledger = list(args)
    ledger[3] = args[3].clone()
    ledger[3][:, 1] = args[3][:, 1].roll(1, 1)
    bad, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    ledger[3].copy_(args[3])
    restored, _, _ = layer.response(nets["internal"], tail, sub, ledger, "internal")
    if (restored - expected[:, 0]).abs().max() > 0.003:
        raise ValueError("Restoration failed")
    _, forced, _ = layer.response(nets["internal"], tail, base, args, "internal")
    return {
        "liveRows": idx.cpu().numpy(),
        "live": np.stack(values, 1),
        "norm": np.stack(norms, 1),
        "restore": restored.cpu().numpy(),
        "stale": bad.cpu().numpy(),
    }, forced


@torch.no_grad()
def capture(tail, tok, d, device):
    start = clock(device)
    base, _ = live.collect(tail, tok, d["general"], device)
    rec, lines = live.collect(tail, tok, d["prompts"], device)
    elapsed = clock(device) - start
    nets, raw = train(tail, rec, d, device)
    data = layer.dataset(d, device, False)
    logits, trace, times = predict(tail, rec, nets, data)
    start = clock(device)
    results, forced = checks(tail, lines, rec, nets, data, logits, base)
    control = live.general(tail, tok, d["general"], device, base, forced)
    raw.update(
        results,
        control=control,
        logits=logits.cpu().numpy(),
        trace=trace.cpu().numpy(),
        testTime=times,
        baseTime=np.array(elapsed),
        checkTime=np.array(clock(device) - start),
        tokens=np.array(
            [line + [-1] * (max(map(len, lines)) - len(line)) for line in lines]
        ),
    )
    for k, tensor in rec.items():
        raw["native_" + k] = tensor.cpu().numpy()
    print("live + general checks", raw["checkTime"], flush=True)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8384 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.file(8383, "data").name, src.PINS[8383])
    if set(d) != {
        "a",
        "h",
        "first",
        "second",
        "trainFirst",
        "trainSecond",
        "trainA",
        "trainH",
        "trainY",
        "general",
        "prompts",
    }:
        raise ValueError("Unexpected input")
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or rev != REVISIONS[j]
    ):
        raise ValueError("Unexpected checkpoint")
    net.to(device)
    ids = days_ids(tok)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(MultiTail(net, ids), tok, d, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8383]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "arms": layer.ARMS,
            "layout": "Account x branch (prior then four single then sixteen paired) x four targets x seven arms x four days. Even accounts English, odd Korean. Traces by trained arm: four old supplier weights then twice (past multiplier, four updated supplier weights, eight exception-state coordinates). Disabled drift, forced KL and both top tokens on general prompts. Seconds.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

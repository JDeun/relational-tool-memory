"""R7919/20. Share frozen states across seven readers and batch live interventions."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoparallel_data as src
import rtm_repair_memoparallel_layer as layer
import torch
from rtm_repair_memolearn_run import collect, pad
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memoparallel_direct import StateWide, Wide
from rtm_repair_memoprecise_run import clock, tokenize
from rtm_repair_tagbank_run import batches

PATHS = (*layer.PATHS, "wide", "statewide")


def tensor(x, device):
    return torch.as_tensor(x, dtype=torch.float32, device=device)


def size(net):
    return sum(t.numel() for t in net.parameters())


def select(width, path, budget, reader=layer.Reader):
    if path == "wide":
        return Wide(width, budget)
    if path == "statewide":
        return StateWide(width, budget)
    return reader(width, path)


def read(net, path, tail, rec, key, trust):
    if path == "wide":
        return net(key, trust), None, None
    if path == "statewide":
        return net(key, trust, rec["h"]), None, None
    return net(tail, rec, key, trust)


def fit(
    tail, rec, key, trust, mass, device, steps=80, *, architecture=layer, loss_fn=None
):
    if (
        trust.shape != (4, len(key), 2)
        or mass.shape != trust.shape
        or len(rec["h"]) != len(key)
    ):
        raise ValueError("Invalid training rotations")
    times = []
    curves = []
    sizes = []
    models = {}
    raw = {}
    budget = size(architecture.Reader(tail.width, "internal"))
    for path in (*architecture.PATHS, "wide", "statewide"):
        torch.manual_seed(784001)
        net = select(tail.width, path, budget, architecture.Reader).to(device)
        before = clock(device)
        opt = torch.optim.AdamW(
            net.parameters(), lr=0.01, weight_decay=0.01, foreach=False
        )
        losses = []
        with torch.enable_grad():
            for step in range(steps):
                idx = step % 4
                opt.zero_grad(set_to_none=True)
                logits, _, _ = read(net, path, tail, rec, key, trust[idx])
                if loss_fn is None:
                    loss = -(mass[idx] * logits.log_softmax(-1)).sum() / mass[idx].sum()
                else:
                    loss = loss_fn(path, logits, mass[idx])
                loss.backward()
                opt.step()
                losses.append(loss.detach())
        times.append(clock(device) - before)
        models[path] = net.eval().requires_grad_(False)
        sizes.append(size(net))
        curves.append(torch.stack(losses).cpu().numpy())
        for k, v in net.state_dict().items():
            raw[path + "_" + k.replace(".", "_")] = v.cpu().numpy()
        print("trained", path, flush=True)
    return models, dict(
        **raw, params=np.array(sizes), loss=np.stack(curves), trainTime=np.array(times)
    )


def profiles(x, device):
    return tensor(src.TRUST, device)[:, None, :].expand(-1, len(x), -1).reshape(-1, 2)


def expand(rec):
    return {k: v.repeat(3, 1) for k, v in rec.items()}


def measure(tail, rec, models, key, device):
    h = expand(rec)
    trust = profiles(key, device)
    k = key.repeat(3, 1, 1)
    scores = []
    times = []
    if len(models) != 7 or next(iter(models)) != "internal":
        raise ValueError("Expected ordered readers")
    for path in models:
        start = clock(device)
        logits, write, gates = read(models[path], path, tail, h, k, trust)
        times.append(clock(device) - start)
        scores.append(logits)
        if path == "internal":
            delta = write
            weights = gates
    scores.append(h["logits"])
    bound = (delta.abs() / layer.prior.legacy.rms(h["h"])).amax(1)
    if bound.max() > layer.LIMIT + 1e-6:
        raise ValueError("Changed write bound")
    return (
        torch.stack(scores, 1).reshape(3, len(key), 8, 2),
        delta.reshape(3, len(key), -1),
        weights.reshape(3, len(key), 3),
        bound.reshape(3, len(key)),
        np.array(times),
    )


def general(tail, initial, after, model, key, idx, device):
    def full(state):
        v = tail.head(state)
        return (
            (tail.cap * (v / tail.cap).tanh() if tail.cap else v)
            .double()
            .log_softmax(-1)
        )

    a, b = full(initial["final"]), full(after["final"])
    error = (a - b).abs().amax(1)
    del b
    rows = []
    for pair in src.TRUST:
        trust = tensor(pair, device).expand(len(idx), -1)
        for j in (0, 1):
            _, step, _ = model(tail, after, key[idx + j], trust)
            forced = full(tail.replay(after["h"] + step, after["skip"], after["aux"]))
            rows.append(
                torch.stack(
                    (
                        error,
                        (a.exp() * (a - forced)).sum(-1),
                        a.argmax(-1),
                        forced.argmax(-1),
                    ),
                    1,
                )
                .cpu()
                .numpy()
            )
            del forced
    return np.stack(rows).reshape(3, 2, len(idx), 4)


def live_check(tail, lines, delta, device):
    live = delta.new_empty(3, len(lines), 2)
    norms = delta.new_empty(3, len(lines))
    for j, (rows, ids) in enumerate(batches(lines)):
        # Three identical token batches, each with a separate intervention.
        y, norm = tail.live(
            ids.to(device).repeat(3, 1), delta[:, rows].reshape(-1, tail.width)
        )
        live[:, rows] = y.reshape(3, len(rows), 2)
        norms[:, rows] = norm.reshape(3, len(rows))
        if j % 50 == 0:
            print("live", j, flush=True)
    return live, norms


@torch.no_grad()
def capture(tail, tok, d, device, *, fit_fn=fit, diagnostics=None):
    np.testing.assert_array_equal(d["profiles"], src.TRUST)
    lines = tokenize(tok, d["testText"].ravel())
    train = tokenize(tok, d["trainText"])
    general_lines = tokenize(tok, d["general"])
    if (len(train), len(lines), len(general_lines)) != (1024, 1024, 120):
        raise ValueError("Changed panel size")
    base, base_err = collect(tail, device, general_lines)
    start = clock(device)
    records, train_err = collect(tail, device, train)
    train_time = clock(device) - start
    print("shared training states", len(train), flush=True)
    models, raw = fit_fn(
        tail,
        records,
        tensor(d["trainKey"], device),
        tensor(d["trainTrust"], device),
        tensor(d["trainMass"], device),
        device,
    )
    del records
    raw.update(trainError=train_err, trainBaseTime=np.array(train_time))
    return evaluate_panel(
        tail,
        tok,
        d,
        device,
        lines,
        general_lines,
        base,
        base_err,
        models,
        raw,
        diagnostics=diagnostics,
    )


@torch.no_grad()
def evaluate_panel(
    tail,
    tok,
    d,
    device,
    lines,
    general_lines,
    base,
    base_err,
    models,
    raw,
    *,
    diagnostics=None,
):
    """Shared evaluation for trained and reloaded readers, with no optimizer."""
    start = clock(device)
    rec, err = collect(tail, device, lines)
    elapsed = clock(device) - start
    keys = tensor(d["testKey"], device).reshape(-1, 3, 19)
    scores, delta, gates, bound, times = measure(tail, rec, models, keys, device)
    if diagnostics is not None:
        raw.update(diagnostics(tail, rec, models, keys, device))
    print("shared evaluation states", len(lines), flush=True)
    start = clock(device)
    live, norms = live_check(tail, lines, delta, device)
    duration = clock(device) - start
    live_error = (live - scores[:, :, 0]).abs().amax(-1)
    if live_error.max() > 0.003:
        raise ValueError("Live discrepancy")
    replay = [base_err, err]
    expected = (
        scores[:, :, 0].reshape(3, 64, 2, 4, 2, 2)[:, :, :, [0, 3]].reshape(3, 512, 2)
    )
    # Both corrected texts are the same, verified separately in the data
    # builder. Read them once and rebuild each direction independently.
    np.testing.assert_array_equal(d["repairedText"], d["repairedCheckText"])
    repaired = tokenize(tok, d["repairedText"])
    fixed, fix_err = collect(tail, device, repaired)
    replay.append(fix_err)
    for kind in ("", "Check"):
        k = tensor(d["repaired" + kind + "Key"], device)
        fresh, _, _ = models["internal"](
            tail, expand(fixed), k.repeat(3, 1, 1), profiles(k, device)
        )
        fresh = fresh.reshape(3, 512, 2)
        error = (expected - fresh).abs().amax(-1)
        if error.max() > 0.003:
            raise ValueError("Repair failed")
        raw["restored" + kind] = fresh.cpu().numpy()
        raw["restore" + kind + "Error"] = error.cpu().numpy()
    final, final_err = collect(tail, device, general_lines)
    replay.append(final_err)
    rows = 2 * ((np.arange(120) * 37) % 512)
    control = general(
        tail,
        base,
        final,
        models["internal"],
        keys,
        torch.as_tensor(rows, device=device),
        device,
    )
    tokens, lengths = pad(lines)
    raw.update(
        control=control,
        controlRows=rows,
        gate=gates.cpu().numpy(),
        relative=bound.cpu().numpy(),
        testTokens=tokens,
        testLength=lengths,
        logits=scores.cpu().numpy().reshape(3, 64, 2, 2, 2, 2, 8, 2),
        live=live.cpu().numpy().reshape(3, 64, 2, 2, 2, 2, 2),
        liveError=live_error.cpu().numpy(),
        writeNorm=norms.cpu().numpy(),
        testTime=times,
        baseTime=np.array(elapsed),
        liveTime=np.array(duration),
        replayError=np.concatenate(replay),
    )
    print(
        "verified",
        live_error.max().item(),
        raw["restoreError"].max(),
        raw["restoreCheckError"].max(),
        flush=True,
    )
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7919 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7918])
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
            "sources": [src.PINS[k] for k in (7918, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "readers": (*PATHS, "disabled"),
            "layout": "Profiles by tool, order, two versions, display, path, label. All seven readers share the frozen state. Three independent live edits batched. General prompts indexed by profile and display, columns disabled error, forced KL, original and forced top. Durations in seconds.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

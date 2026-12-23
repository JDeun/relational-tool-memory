"""R8405/06. Read the sealed account, then intervene in the actual request."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memodaypair_data as prior
import rtm_repair_memodaypair_layer as layer
import rtm_repair_memotwofetch_data as src
import torch
from rtm_repair_memodayhold_run import frozen
from rtm_repair_memodaypair_run import REVISIONS, clock
from rtm_repair_memomatrix_live import validate
from rtm_repair_memomatrix_tail import MultiTail, days_ids
from rtm_repair_memotwoacct_collect import _batches


def select(d, j):
    name = src.MODELS[j]
    # A model sees only the records fetched by its own primary route.
    allowed = d["access"][j, :, 0] >= 0
    if allowed[768:].any() or not allowed.any():
        raise ValueError("Unexpected addressed rows")
    rows = np.flatnonzero(allowed)
    obs = {}
    for key in ("a", "h", "probes", "receipts"):
        v = d[key][j]
        if (v[~allowed] != -1).any() or not np.isin(v[allowed], np.arange(4)).all():
            raise ValueError("Unrequested observation or missing value")
        obs[key] = v[rows]
    return {
        **obs,
        "rows": rows,
        "tokens": d[name + "Tokens"],
        "top": d[name + "Top"],
        "item": d["item"][rows],
        "korean": d["korean"][rows],
    }


def arguments(d, device):
    def indices(key):
        return torch.as_tensor(d[key], dtype=torch.long, device=device)

    days = torch.eye(4, device=device)
    return (
        days[indices("a")],
        days[indices("h")],
        indices("probes"),
        days[indices("receipts")],
        indices("item"),
    )


def inactive(net, token_table, rows, device):
    # Exercise the bypass using each original input without an answer prefix.
    ids = token_table[rows]
    original = np.empty(len(ids), np.int64)
    difference = np.empty(len(ids), float)
    for length, loc in _batches((ids >= 0).sum(1)):
        x = torch.as_tensor(ids[loc, :length], device=device)

        def forward(x):
            return net(input_ids=x, use_cache=False, logits_to_keep=1).logits[:, 0]

        clean = forward(x)
        bypass = forward(x)
        difference[loc] = (clean - bypass).abs().amax(-1).cpu().numpy()
        original[loc] = bypass.argmax(-1).cpu().numpy()
    return original, difference


def collect(tail, lines, device):
    rec = {}
    for length, rows in _batches(list(map(len, lines))):
        ids = torch.as_tensor([lines[i] for i in rows], device=device)
        for key, v in tail.collect(ids).items():
            if key not in rec:
                rec[key] = v.new_empty((len(lines), v.shape[1]))
            rec[key][rows] = v
    return rec


@torch.no_grad()
def capture(tail, tok, d, device, archive):
    start = clock(device)
    rows = d["rows"]
    blocked = np.setdiff1d(np.arange(len(d["tokens"])), rows)
    top, drift = inactive(tail.net, d["tokens"], blocked, device)
    cold = clock(device) - start
    print("bypass", len(blocked), cold, flush=True)
    suffix = [
        list(tok(s, add_special_tokens=False).input_ids) for s in ("\nDays:", "\n일수:")
    ]
    lines = []
    for i, lang in zip(rows, d["korean"], strict=True):
        tokens = d["tokens"][i]
        lines.append(tokens[tokens >= 0].tolist() + suffix[int(lang)])
    rec = collect(tail, lines, device)
    shared = clock(device) - start - cold
    print("long", len(rows), shared, flush=True)
    args = arguments(d, device)
    short = d["item"] - 2 + 6 * d["korean"]
    ref = {
        k[7:]: torch.as_tensor(v[short], device=device)
        for k, v in archive.items()
        if k.startswith("native_")
    }
    nets = {path: frozen(path, tail.width, archive, device) for path in layer.PATHS}
    scores, steps, times = [], [], []
    for path in layer.PATHS:
        then = clock(device)
        result, delta, _ = layer.response(nets[path], tail, rec, args, path)
        times.append(clock(device) - then)
        scores.append(result)
        if path != "direct":
            steps.append(delta)
    scores.extend(
        [
            rec["logits"],
            layer.response(nets["internal"], tail, ref, args, "internal")[0],
        ]
    )
    # Same request, same pair of responses, different placement of the write.
    actual, norm = [], []
    idx = torch.arange(len(rows), device=device)
    for i, delta in enumerate(steps):
        logits, size = validate(tail, lines, idx, delta, scores[i], external=bool(i))
        actual.append(logits)
        norm.append(size)
    ledger = list(args)
    ledger[3] = args[3].clone()
    ledger[3][:, 1] = args[3][:, 1].roll(1, 1)
    bad, _, _ = layer.response(nets["internal"], tail, rec, ledger, "internal")
    ledger[3].copy_(args[3])
    revised, _, _ = layer.response(nets["internal"], tail, rec, ledger, "internal")
    if (revised - scores[0]).abs().max() > 0.003 or drift.max() > 0.003:
        raise ValueError("Correction or bypass drift")
    print("live and repaired", clock(device) - start, flush=True)
    return {
        "rows": rows,
        "blocked": blocked,
        "top": top,
        "priorTop": d["top"][blocked],
        "drift": drift,
        "logits": torch.stack(scores, 1).cpu().numpy(),
        "live": np.stack(actual, 1),
        "norm": np.stack(norm, 1),
        "stale": bad.cpu().numpy(),
        "restore": revised.cpu().numpy(),
        "times": np.array([cold, shared, *times]),
        "length": np.array(list(map(len, lines))),
        "suffix": np.array(
            [s + [-1] * (max(map(len, suffix)) - len(s)) for s in suffix]
        ),
    }


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8405 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = select(src.io.load(root / src.file(8404, "data").name, src.PINS[8404]), j)
    archive = src.io.load(root / prior.file(8384 + j, name).name, src.PINS[8384 + j])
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
    raw = capture(MultiTail(net, ids), tok, d, device, archive)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone or nonfinite result")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[8404], src.PINS[8384 + j]],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "ids": ids,
            "layout": "Active rows: full internal, full external, learned direct, native, short internal. Live passes for both edits. Inactive rows: token maxima before retrieval and on bypass, full vocabulary drift from repeated original. Timing in seconds for bypass, collection and three readers.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

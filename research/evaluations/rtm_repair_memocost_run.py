"""R7482–83. Measure a common prefix once and rotate seven conditional readers."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memobind_layer as layer
import rtm_repair_memocost_data as src
import torch
from rtm_repair_apimemo_relation import compare
from rtm_repair_memolearn_layer import Memory
from rtm_repair_memolearn_layer import response as previous
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memolive_layer import Episode, Live


def margin(y):
    if y.shape != (2, 2):
        raise ValueError("A reversed pair is required")
    a, b = y.detach().cpu().double().tolist()
    return (a[0] - a[1]) - (b[0] - b[1])


def load(name, d, device):
    old = Live({k: d[name + "_old_" + k] for k in src.WEIGHTS}, device)
    models = []
    for where in ("internal", "external"):

        def key(k, where=where):
            return d[name + "_" + where + "_" + k.replace(".", "_")]

        metric = key("metric.weight")
        model = layer.Bounded(len(key("direction")), len(metric))
        model.load_state_dict(
            {k: torch.as_tensor(key(k)) for k in model.state_dict()}, strict=True
        )
        models.append(model.to(device).eval().requires_grad_(False))
    return old, *models


class Access:
    def __init__(self, values):
        self.values = values
        self.count = 0

    def fetch(self):
        self.count += 1
        x, a, y, b, q, u, v = self.values
        return Episode((x, a), (y, b), (q, u, v))


def read(method, active, tail, rec, models, store):
    if method not in range(7):
        raise ValueError("Unknown method")
    if method == 1 or (not active and method != 2):
        return margin(rec["logits"])
    entry = store.fetch()
    if method == 4:
        return float(compare(*entry.past, *entry.probe, *entry.query)[2])
    old, model, external = models
    device = rec["h"].device
    x, y, q = entry.encode()

    def repeat(t):
        return torch.as_tensor(t, dtype=torch.float32, device=device).expand(2, -1)

    a, b = repeat(x), repeat(y)
    q = torch.as_tensor(np.asarray(q), device=device, dtype=torch.float32)
    q = torch.stack([q, q.flip(0)])
    if method == 3:
        value = previous(old.adapter, tail, rec, Memory(a, b).read(q), "internal")[0]
    else:
        key = layer.mix(*layer.distances(a, b, q))
        if method == 5:
            score = (model.diagonal(rec["h"]) * key).sum(1, keepdim=True)
            value = torch.cat([score, -score], 1)
        else:
            value = layer.response(
                tail, rec, external if method == 6 else model, key, external=method == 6
            )[0]
    return margin(value)


def timed(fn, device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    start = perf_counter()
    value = fn()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    return value, perf_counter() - start


def audit(tail, rec, models, active, values, start, device):
    store = Access(values)
    elapsed = np.empty((5, 7))
    scores = np.empty((6, 7))
    reads = np.empty((6, 7), int)
    votes = np.empty((6, 7), int)
    for row in range(6):
        for method in np.roll(np.arange(7), start + row):
            before = store.count

            def query(method=int(method)):
                gap = read(method, active, tail, rec, models, store)
                return gap, int(gap > 1e-12) - int(gap < -1e-12)

            (score, vote), duration = timed(query, device)
            reads[row, method] = store.count - before
            votes[row, method] = vote
            scores[row, method] = score
            if row:
                elapsed[row - 1, method] = duration
    return elapsed, scores, reads, votes


def capture(net, name, models, d, device, ids):
    tail = Tail(net, ids)
    durations, all_logits, details = [], [], []
    x = d[name + "_ids"]
    lengths = d[name + "_tokens"]
    for i, values in enumerate(d["calls"]):
        records = []
        times = []
        for pair, n in zip(x[i], lengths[i], strict=True):
            if n[0] != n[1] or n[0] <= 0 or not (pair[:, n[0] :] == -1).all():
                raise ValueError("Invalid padding")

            def compute(pair=pair, size=int(n[0])):
                return tail.collect(
                    torch.as_tensor(pair[:, :size], device=device, dtype=torch.long)
                )

            rec, dt = timed(compute, device)
            records.append(rec)
            times.append(dt)

        def bind(records=records):
            return (margin(records[1]["logits"]) < -1e-12) == (
                margin(records[2]["logits"]) < -1e-12
            )

        active, dt = timed(bind, device)
        durations.append([*times, dt])
        all_logits.append(torch.stack([r["logits"] for r in records]).cpu().numpy())
        details.append(audit(tail, records[0], models, active, values, i, device))
        if i % 8 == 7:
            print("measured", i + 1, flush=True)
    out = {
        k: np.stack(z)
        for k, z in zip(
            ("readSeconds", "scores", "reads", "votes"),
            zip(*details, strict=True),
            strict=True,
        )
    }
    return dict(
        out, seconds=np.array(durations), logits=np.stack(all_logits), tokens=lengths
    )


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7482 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7481])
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
    models = load(name, d, device)
    params = list(net.parameters()) + [
        p for model in models for p in model.parameters()
    ]
    versions = [t._version for t in params]
    raw = capture(net, name, models, d, device, ids)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7481, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": int(raw["tokens"].size),
            "forwardTokens": int(raw["tokens"].sum()),
            "layout": "Five pairs of tokens per item. First five times are synchronized forward passes, sixth is binding. Each read includes feature extraction, access, intervention and choice. Scores and accesses include warm-up, reader times exclude warm-up.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

"""R7476–77. Fit on old calls, then bind two unseen aliases and replay both worlds."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memobind_data as src
import rtm_repair_memobind_layer as layer
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memolearn_layer import Memory
from rtm_repair_memolearn_layer import response as previous
from rtm_repair_memolearn_run import collect, materialize, observations, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memolive_layer import Live
from rtm_repair_tagbank_run import batches


def train(tail, tok, device, train_calls, features, rows):
    records, keys, targets, errors, texts = [], [], [], [], []
    for turn in range(3):
        order = np.roll(np.arange(3), -turn)
        lines, _, _ = materialize(tok, train_calls[:, order], rows)
        texts.extend(lines)
        rec, err = collect(tail, device, lines)
        errors.append(err)
        for world in (0, 1):
            trio = tensors(device, *observations(features[:, order], rows, world))
            keys.append(layer.mix(*layer.distances(*trio)))
            records.append(rec)
            targets.extend(rows[:, 2] ^ world)
    joined = {k: torch.cat([v[k] for v in records]) for k in records[0]}
    dist = torch.cat(keys)
    target = torch.as_tensor(np.array(targets), device=device, dtype=torch.long)
    weights, models = {}, []
    for name in ("internal", "external"):
        model, curve = layer.fit(
            tail, joined, dist, target, external=name == "external"
        )
        weights[name + "Loss"] = curve.cpu().numpy()
        for k, v in model.state_dict().items():
            weights[name + "_" + k.replace(".", "_")] = v.cpu().numpy()
        models.append(model)
        print("trained", name, flush=True)
    weights["parameters"] = np.array(
        [sum(p.numel() for p in net.parameters()) for net in models]
    )
    if weights["parameters"][0] != weights["parameters"][1]:
        raise ValueError("Unmatched weights")
    return models, weights, texts, np.concatenate(errors)


def ordered(phi, rows, world):
    i, rev = rows[:, 0], rows[:, -1]
    order = np.stack([rev, 1 - rev], axis=1)
    q = np.take_along_axis(phi[i, 2], order[..., None], axis=1)
    return phi[i, 0, world], phi[i, 1, world], q, phi[i, 0, 1 - world]


def answers(tail, rec, live, models, observed):
    a, b, q, wrong = observed
    local, common = layer.distances(a, b, q)
    model, ext = models
    mixed = layer.mix(local, common)
    legacy = previous(live.adapter, tail, rec, Memory(a, b).read(q), "internal")[0]
    joint, score = layer.response(tail, rec, model, mixed)
    outside = layer.response(tail, rec, ext, mixed, external=True)[0]

    def write(dist):
        return layer.response(tail, rec, model, dist)[0]

    revised = []
    for first in (wrong, None, a):
        revised.append(write(layer.mix(*layer.distances(first, b, q))))
    return torch.stack(
        [
            rec["logits"],
            legacy,
            joint,
            outside,
            score,
            write(local),
            write(common),
            *revised,
        ]
    )


def probe(tail, lines, device):
    y = np.empty((len(lines), 2), np.float32)
    visited = np.zeros(len(lines), int)
    for ix, x in batches(lines):
        y[ix] = tail.collect(x.to(device))["logits"].cpu().numpy()
        visited[ix] += 1
    if not (visited == 1).all():
        raise ValueError("Incomplete source selection")
    return y


def capture(net, tok, live, d, device, ids):
    tail = Tail(net, ids)
    start = perf_counter()
    models, raw, train_texts, err = train(
        tail, tok, device, d["train"], d["trainPhi"], d["rows"]
    )
    raw["trainError"] = err
    clocks = [perf_counter() - start]
    main, name, function, role = prompts(tok, d)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Changed row definitions")
    raw["neutral"], raw["tokens"] = pad(train_texts + main + name + function + role)
    raw["counts"] = np.array(list(map(len, (train_texts, main, name, function, role))))
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    raw["h"] = rec["h"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    y = []
    for world in (0, 1):
        start = perf_counter()
        quartet = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        y.append(answers(tail, rec, live, models, quartet).cpu().numpy())
        clocks.append(perf_counter() - start)
    raw["logits"] = np.stack(y, axis=1)
    for key, lines, shape in (
        ("name", name, (32, 2, 2, 2, 2)),
        ("function", function, (32, 2, 2, 2, 2)),
        ("role", role, (32, 2, 2, 2, 2, 2, 2)),
    ):
        start = perf_counter()
        raw[key] = probe(tail, lines, device).reshape(shape)
        clocks.append(perf_counter() - start)
        print("source", key, len(lines), flush=True)
    raw["seconds"] = np.array(clocks)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7476 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7475])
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
    live = Live({k: d[name + "_" + k] for k in src.WEIGHTS}, device)
    params = list(net.parameters()) + list(live.parameters())
    versions = [t._version for t in params]
    raw = capture(net, tok, live, d, device, ids)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7475, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "forwardRows": len(raw["tokens"]),
            "forwardTokens": int(raw["tokens"].sum()),
            "layout": "Train, main, instruction, function label and role. Seconds for train, main, ten readouts per world, and each probe group. Logits off/legacy/internal/external/distance/individual/center/wrong/omit/restored.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

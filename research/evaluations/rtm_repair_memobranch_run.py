"""R7504–05. Read two verified histories without exposing either world bit."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memobranch_data as src
import rtm_repair_memobranch_layer as layer
import torch
from rtm_repair_memobind_run import ordered, probe
from rtm_repair_memobranch_prompt import all_lines
from rtm_repair_memolearn_run import collect, materialize, observations, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_unique_run import general


def train(tail, tok, device, calls, new, rows, split):
    records, full, targets, errors, texts = [], [], [], [], []
    for turn in range(3):
        order = np.roll(np.arange(3), -turn)
        lines, _, _ = materialize(tok, calls[:, order], rows)
        texts.extend(lines)
        rec, err = collect(tail, device, lines)
        errors.append(err)
        for w in (0, 1):
            features = tensors(device, *observations(new[:, order], rows, w))
            full.append(layer.measure(*features))
            records.append(rec)
            targets.extend(rows[:, 2] ^ w)
    joined = {k: torch.cat([v[k] for v in records]) for k in records[0]}
    target = torch.as_tensor(np.array(targets), device=device, dtype=torch.long)
    weights, models = {}, []
    joined["replayed"] = tail.replay(joined["h"], joined["skip"], joined["aux"])
    dist = torch.cat(full)
    for name in layer.MODES:
        model, curve = layer.fit(tail, joined, dist, target, name, split)
        weights[name + "Loss"] = curve.cpu().numpy()
        for k, v in model.state_dict().items():
            weights[name + "_" + k.replace(".", "_")] = v.cpu().numpy()
        models.append(model)
        print("trained", name, flush=True)
    weights["parameters"] = np.array(
        [sum(p.numel() for p in net.parameters()) for net in models]
    )
    if len(set(weights["parameters"])) != 1:
        raise ValueError("Unmatched weights")
    return models, weights, texts, np.concatenate(errors)


def answers(tail, rec, models, features, wrong_probe):
    a, b, q, wrong = features
    dist = layer.measure(a, b, q)
    off = tail.project(rec["replayed"])
    logits = [off]
    for net, mode in zip(models, layer.MODES, strict=True):
        value, z = layer.response(tail, rec, net, dist, mode)
        if mode == "internal":
            stored = z
        logits.append(value)

    def write(key):
        return layer.response(tail, rec, models[0], key, "internal")[0]

    for earlier, current in (
        (wrong, b),
        (None, b),
        (a, b),
        (a, wrong_probe),
        (wrong, wrong_probe),
        (None, a),
    ):
        logits.append(write(layer.measure(earlier, current, q)))
    for j in (0, 1):
        only = dist.clone()
        only[:, 1 - j] = 0
        logits.append(write(only))
    return torch.stack(logits), stored


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    main, asked, called, color = all_lines(tok, d)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display")
    models, raw, train_texts, err = train(
        tail, tok, device, d["train"], d["trainPhi"], d["rows"], d["oldPhi"].shape[-1]
    )
    raw["trainError"] = err
    clocks = [perf_counter() - start]
    versions = [p._version for m in models for p in m.parameters()]
    raw["neutral"], raw["tokens"] = pad(train_texts + main + asked + called + color)
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    raw["h"] = rec["h"].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    values, channels = [], []
    for world in (0, 1):
        start = perf_counter()
        features = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        logits, z = answers(tail, rec, models, features, other)
        values.append(logits.cpu().numpy())
        channels.append(z.cpu().numpy())
        clocks.append(perf_counter() - start)
    raw["logits"] = np.stack(values, axis=1)
    raw["channels"] = np.stack(channels)
    for label, lines in (("name", asked), ("function", called), ("color", color)):
        start = perf_counter()
        shape = (32, 2, 2, 2, 2, 2) if label == "color" else (32, 2, 2, 2, 2)
        raw[label] = probe(tail, lines, device).reshape(shape)
        clocks.append(perf_counter() - start)
        print("checked", label, len(lines), flush=True)
    raw["seconds"] = np.array(clocks)
    if versions != [p._version for mod in models for p in mod.parameters()]:
        raise ValueError("Changed trained reader")
    after = general(net, tok, device, d["general"])
    raw.update(
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7504 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7503])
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
    raw = capture(net, tok, name, d, device, ids)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7503, 6899 + j)],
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
            "layout": "Training 384, main 1024, name and function 256 each, color 512. Logits off, internal, single, external, direct, bad past, omit, restored, bad probe, both bad, past only, individual only, shared only. Last two are channel ablations. Ordinary controls outside this token count.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

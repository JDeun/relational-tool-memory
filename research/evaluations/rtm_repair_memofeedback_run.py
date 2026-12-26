"""R7537–38. Read two verified histories without exposing either world bit."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memofeedback_data as src
import rtm_repair_memofeedback_layer as layer
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered, probe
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


def restore(d, name, device):
    width = d[name + "_internal_direction"].shape[1]
    old = layer.parallel.Write(width, d["testPhi"].shape[-1], d["oldPhi"].shape[-1])
    state = {
        k: torch.as_tensor(d[name + "_internal_" + k.replace(".", "_")])
        for k in old.state_dict()
    }
    old.load_state_dict(state, strict=True)
    return old.eval().requires_grad_(False).to(device)


def answers(tail, rec, models, old, features, wrong_probe):
    a, b, q, wrong = features
    values, scales, scores = [], [], []
    for earlier, current in (
        (a, b),
        (wrong, b),
        (None, b),
        (a, b),
        (a, wrong_probe),
        (wrong, wrong_probe),
        (None, a),
    ):
        dist = layer.measure(earlier, current, q)
        row, weight = [], []
        for mode, net in zip(layer.MODES, models, strict=True):
            v, s, z = layer.response(tail, rec, net, dist, mode)
            if mode == "feedback":
                scores.append(z)
            row.append(v)
            weight.append(s)
        row.append(layer.response(tail, rec, models[0], dist, "disabled")[0])
        row.append(layer.parallel.response(tail, rec, old, dist, "internal")[0])
        values.append(torch.stack(row))
        scales.append(torch.stack(weight))
    # Force identical answer features independently of any natural collisions.
    tie = layer.measure(a, b, q[:, :1].expand_as(q))
    zeros = []
    for mode, net in zip(layer.MODES, models, strict=True):
        value, s, z = layer.response(tail, rec, net, tie, mode)
        expected = (
            torch.zeros_like(value)
            if mode == "direct"
            else tail.project(rec["replayed"])
        )
        if (
            z.any()
            or not torch.equal(s, torch.ones_like(s))
            or not torch.equal(value, expected)
        ):
            raise ValueError("Identical choices received a nonzero write")
        zeros.append(z.abs().amax())
    return (
        torch.stack(values),
        torch.stack(scales),
        torch.stack(scores),
        torch.stack(zeros),
    )


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    main, asked, _, _ = prompts(tok, d)
    old = restore(d, name, device)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display")
    models, raw, train_texts, err = train(
        tail, tok, device, d["train"], d["trainPhi"], d["rows"], d["oldPhi"].shape[-1]
    )
    raw["trainError"] = err
    clocks = [perf_counter() - start]
    versions = [p._version for m in models for p in m.parameters()]
    raw["neutral"], raw["tokens"] = pad(train_texts + main + asked)
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    raw["h"] = rec["h"].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    raw["off"] = tail.project(rec["replayed"]).cpu().numpy()
    values, scales, channels, ties = [], [], [], []
    for world in (0, 1):
        start = perf_counter()
        features = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        logits, s, z, zeros = answers(tail, rec, models, old, features, other)
        scales.append(s.cpu().numpy())
        ties.append(zeros.cpu().numpy())
        values.append(logits.cpu().numpy())
        channels.append(z.cpu().numpy())
        clocks.append(perf_counter() - start)
    raw["logits"] = np.stack(values, axis=2)
    raw["scale"] = np.stack(scales, axis=2)
    raw["identical"] = np.stack(ties)
    raw["channels"] = np.stack(channels)
    start = perf_counter()
    raw["name"] = probe(tail, asked, device).reshape(32, 2, 2, 2, 2)
    clocks.append(perf_counter() - start)
    print("checked", len(asked), flush=True)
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
    n = 7537 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7536])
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
            "sources": [src.PINS[k] for k in (7536, 6899 + j)],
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
            "layout": "Training 384, main 1024, name 256. Logits by condition, reader, world, row, option. Conditions clean, wrong past, omit past, restore, wrong check, both wrong, past alone. Readers feedback, vector, external, direct, disabled, previous parallel. Scale only for trained readers. Channels by world, condition, row, component. Ordinary controls counted separately.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

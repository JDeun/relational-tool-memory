"""R7489–90. Preserve position in observed calls and use identical neutral replay."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memobind_layer as layer
import rtm_repair_memopos_data as src
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered
from rtm_repair_memolearn_run import collect, materialize, observations, pad, tensors
from rtm_repair_memolearn_tail import Tail
from torch.nn.functional import pad as expand


def padded(trio, width):
    diff = width - trio[0].shape[-1]
    if diff <= 0:
        raise ValueError("Missing additional features")
    return tuple(expand(t, (0, diff)) for t in trio)


def constant_location(trio, n):
    # Preserve the original-coordinate scaling exactly. All candidates, past and
    # probe use the same unit location direction, so it contributes zero distance.
    values = []
    for x in trio:
        y = x.clone()
        y[..., n:] = 0
        y[..., n] = 0.5
        values.append(y)
    return tuple(values)


def train(tail, tok, device, calls, old, new, rows):
    scaled = []
    records, full, controls, targets, errors, texts = [], [], [], [], [], []
    for turn in range(3):
        order = np.roll(np.arange(3), -turn)
        lines, _, _ = materialize(tok, calls[:, order], rows)
        texts.extend(lines)
        rec, err = collect(tail, device, lines)
        errors.append(err)
        for w in (0, 1):
            base = tensors(device, *observations(old[:, order], rows, w))
            features = tensors(device, *observations(new[:, order], rows, w))
            controls.append(layer.mix(*layer.distances(*padded(base, new.shape[-1]))))
            scaled.append(
                layer.mix(*layer.distances(*constant_location(features, old.shape[-1])))
            )
            full.append(layer.mix(*layer.distances(*features)))
            records.append(rec)
            targets.extend(rows[:, 2] ^ w)
    joined = {k: torch.cat([v[k] for v in records]) for k in records[0]}
    target = torch.as_tensor(np.array(targets), device=device, dtype=torch.long)
    weights, models = {}, []
    for name in ("internal", "base", "external", "scaled"):
        dist = torch.cat(
            controls if name == "base" else scaled if name == "scaled" else full
        )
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
    if len(set(weights["parameters"])) != 1:
        raise ValueError("Unmatched weights")
    return models, weights, texts, np.concatenate(errors)


def read_distances(past, probe, q):
    # Equal feature rows make both mathematical contrasts zero regardless of
    # the records or hidden state. Enforce this before applying the learned
    # direction at inference, independent of GPU reduction roundoff.
    local, common = layer.distances(past, probe, q)
    same = (q[:, 0] == q[:, 1]).all(-1, keepdim=True)
    return local.masked_fill(same, 0), common.masked_fill(same, 0)


def answers(tail, rec, models, base, new, other):
    model, control, ext = models
    a, b, q, wrong = new
    local, common = read_distances(a, b, q)
    mixed = layer.mix(local, common)
    replayed = tail.replay(rec["h"], rec["skip"], rec["aux"])
    neutral = tail.project(replayed)
    old = layer.mix(*read_distances(*padded(base[:3], a.shape[-1])))
    reference = layer.response(tail, rec, control, old)[0]
    joint, score = layer.response(tail, rec, model, mixed)
    outside = layer.response(
        tail, {**rec, "final": replayed}, ext, mixed, external=True
    )[0]

    def write(dist):
        return layer.response(tail, rec, model, dist)[0]

    def revise(past, probe):
        return write(layer.mix(*read_distances(past, probe, q)))

    return torch.stack(
        [
            neutral,
            joint,
            reference,
            outside,
            score,
            revise(wrong, b),
            revise(None, b),
            revise(a, b),
            write(local),
            write(common),
            revise(a, other),
            revise(wrong, other),
            revise(None, a),
        ]
    )


def check_inputs(d, name, aux):
    lengths = d[name + "_auxLen"]
    ids = d[name + "_auxIds"]
    if (
        len(aux) != 512
        or not np.array_equal(lengths, list(map(len, aux)))
        or any(
            not np.array_equal(row[:n], v)
            for row, n, v in zip(ids, lengths, aux, strict=True)
        )
    ):
        raise ValueError("Cached gate did not see identical inputs")


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    start = perf_counter()
    models, raw, train_texts, err = train(
        tail, tok, device, d["train"], d["trainOld"], d["trainPhi"], d["rows"]
    )
    raw["trainError"] = err
    clocks = [perf_counter() - start]
    main, asked, called, _ = prompts(tok, d)
    check_inputs(d, name, asked + called)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display grid")
    raw["neutral"], raw["tokens"] = pad(train_texts + main)
    versions = [p._version for mod in models for p in mod.parameters()]
    start = perf_counter()
    rec, errors = collect(tail, device, main)
    raw["h"] = rec["h"].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["replayError"] = errors
    clocks.append(perf_counter() - start)
    print("main rows", len(main), flush=True)
    scaled_rows = []
    y = []
    for world in (0, 1):
        start = perf_counter()
        base = tensors(device, *ordered(d["oldPhi"], src.ROWS, world))
        new = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        y.append(answers(tail, rec, models[:3], base, new, other).cpu().numpy())
        control = constant_location(new[:3], base[0].shape[-1])
        key = layer.mix(*read_distances(*control))
        scaled_rows.append(layer.response(tail, rec, models[3], key)[0].cpu().numpy())
        clocks.append(perf_counter() - start)
    if versions != [p._version for mod in models for p in mod.parameters()]:
        raise ValueError("Changed trained reader")
    raw["logits"] = np.stack(y, axis=1)
    raw["seconds"] = np.array(clocks)
    raw["scaledLogits"] = np.stack(scaled_rows)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7489 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7488])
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
            "sources": [src.PINS[k] for k in (7488, 6899 + j)],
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
            "layout": "Train and main only. Fixed gate prompts checked by token. Matched replay neutral, position, padded, external, prewrite, bad past, no past, restored, individual, shared, bad probe, both bad, past alone. Identical candidates have zero feature contrast at read time. Separate fourth equal-size diagnostic uses constant position and scaled old coordinates.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

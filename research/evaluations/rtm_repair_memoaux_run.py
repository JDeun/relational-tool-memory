"""R7642–43. Train matched readers with or without per-tool outcome supervision."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoaux_data as src
import rtm_repair_memoaux_layer as layer
import torch
from rtm_repair_memojoin_run import inputs, live
from rtm_repair_memolearn_run import collect, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_unique_run import general


def tokens(tok, queries, rows):
    if queries.shape != (64, 2, 3):
        raise ValueError("Only query inputs and options allowed")
    return [
        list(tok(src.prompt(queries, row), add_special_tokens=True).input_ids)
        for row in rows
    ]


def targets(rows, world):
    first = 1 - (rows[:, 2:4] ^ world[None])
    return (first[:, 0] ^ first[:, 1] ^ rows[:, 4]), first


def train(tail, device, tok, calls, phi, rows, split):
    lines = tokens(tok, calls[:, :, 1], rows)
    rec, errors = collect(tail, device, lines)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    repeated = {k: v.repeat(4, 1) for k, v in rec.items()}
    features = []
    sign = []
    labels = []
    individual = []
    for world in src.WORLDS:
        x, t = inputs(phi, rows, world)
        features.append(x)
        sign.append(t)
        y, first = targets(rows, world)
        labels.append(y)
        individual.append(first)
    x, t = tensors(device, np.concatenate(features), np.concatenate(sign))
    y = torch.as_tensor(np.concatenate(labels), device=device, dtype=torch.long)
    side = tensors(device, np.concatenate(individual))[0]
    models = []
    curves = []
    raw = {
        "trainError": errors,
        "trainTarget": y.cpu().numpy(),
        "trainSides": side.cpu().numpy(),
    }
    raw["trainIds"], raw["trainLengths"] = pad(lines)
    for mode in layer.MODES:
        model, curve = layer.fit(tail, repeated, x, t, y, side, mode, split)
        models.append(model)
        curves.append(curve.cpu().numpy())
        for k, v in model.state_dict().items():
            raw[mode + "_" + k.replace(".", "_")] = v.cpu().numpy()
        print("trained", mode, flush=True)
    raw["curve"] = np.stack(curves)
    raw["parameters"] = np.array(
        [sum(p.numel() for p in m.parameters()) for m in models]
    )
    if len(set(raw["parameters"])) != 1:
        raise ValueError("Unmatched parameters")
    return models, raw


def answers(tail, rec, models, phi, rows, device, idx, worlds):
    def run(world):
        return layer.paths(
            tail, rec, models, *tensors(device, *inputs(phi, rows, world))
        )

    logits, steps, signals, sides = [], [], [], []
    for world in src.WORLDS:
        y, s, z, v = run(world)
        logits.append(y.cpu().numpy())
        steps.append(s[:, idx].cpu().numpy())
        signals.append(z.cpu().numpy())
        sides.append(v.cpu().numpy())
    # Rebuild every corrected ledger following each of the other world writes.
    errors = []
    for j in (1, 2, 3, 0):
        y, s, z, v = run(src.WORLDS[j])
        errors.append(np.max(abs(y.cpu().numpy() - logits[j]), axis=(1, 2)))
        np.testing.assert_array_equal(z.cpu().numpy(), signals[j])
        np.testing.assert_array_equal(v.cpu().numpy(), sides[j])
        np.testing.assert_array_equal(s[:, idx].cpu().numpy(), steps[j])
    if np.max(errors) > 0:
        raise ValueError("Incorrectly restored ledger")
    st = (
        np.stack(steps)
        .transpose(0, 2, 1, 3)[worlds, np.arange(len(idx))]
        .transpose(1, 0, 2)
    )
    return {
        "logits": np.stack(logits),
        "signals": np.stack(signals),
        "sideLogit": np.stack(sides),
        "restoreError": np.asarray(errors),
        "liveStep": st,
    }


def capture(net, tok, name, d, device, ids):
    if not np.array_equal(d["rows"], src.ROWS) or not np.array_equal(
        d["worlds"], src.WORLDS
    ):
        raise ValueError("Changed panel")
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    models, raw = train(
        tail,
        device,
        tok,
        d["train"],
        d["trainPhi"],
        d["trainRows"],
        d["oldPhi"].shape[-1],
    )
    clocks = [perf_counter() - start]
    versions = [v._version for m in models for v in m.parameters()]
    start = perf_counter()
    main = tokens(tok, d["runs"][:, :, 1], d["rows"])
    raw["neutral"], raw["tokens"] = pad(main)
    rec, raw["replayError"] = collect(tail, device, main)
    rec["replayed"] = tail.replay(rec["h"], rec["skip"], rec["aux"])
    for k in ("h", "skip", "aux", "replayed"):
        raw[k] = rec[k].cpu().numpy()
    raw["native"] = rec["logits"].cpu().numpy()
    raw["off"] = tail.project(rec["replayed"]).cpu().numpy()
    print("main rows", len(main), flush=True)
    raw.update(
        answers(
            tail,
            rec,
            models,
            d["testPhi"],
            d["rows"],
            device,
            d["liveRows"],
            d["liveWorld"],
        )
    )
    clocks.append(perf_counter() - start)
    start = perf_counter()
    live(tail, rec, main, d, device, raw)
    clocks.append(perf_counter() - start)
    print("live", raw["liveError"].max(), flush=True)
    raw["seconds"] = np.array(clocks)
    if versions != [v._version for m in models for v in m.parameters()]:
        raise ValueError("Changed adapter")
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
    n = 7642 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7641])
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
            "sources": [src.PINS[k] for k in (7641, 6899 + j)],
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
            "layout": "Train 256 prompts times four worlds. Logits by four worlds, eight modes (internal, left only, right only, external SiLU, direct bilinear, episode only, relation only, internal without side supervision), 1024 displays and option. Full forward checks for off and three internal paths on 64 rows. Side logits indexed by world, supervised/unsupervised, display and side. Training traces track combined, joint and auxiliary losses. Ordinary panel separate.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

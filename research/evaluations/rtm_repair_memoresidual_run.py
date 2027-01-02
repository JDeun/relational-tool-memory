"""R7754–55. Compare true, static and mismatched learned gains in the decoder."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoresidual_data as src
import rtm_repair_memoresidual_layer as layer
import torch
from rtm_repair_memofactor_run import read, tokens
from rtm_repair_memolearn_run import collect, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_memopolar_run import check_live, influence
from rtm_repair_unique_run import general


def answers(tail, rec, models, phi, rows, device, idx, worlds, controls):
    bank = phi[:, :, 0]

    def ledger(world):
        return np.stack([bank[:, k, v] for k, v in enumerate(world)], 1)

    def run(slots):
        return layer.paths(
            tail,
            rec,
            models,
            controls,
            *tensors(device, *read(slots, phi[:, :, 1], rows)),
        )

    logits, steps, signals, sides = [], [], [], []
    ctrl, aux = [], []
    for world in src.WORLDS:
        y, s, z, v, c, f = run(ledger(world))
        logits.append(y.cpu().numpy())
        steps.append(s[:, idx].cpu().numpy())
        signals.append(z.cpu().numpy())
        sides.append(v.cpu().numpy())
        ctrl.append(c.cpu().numpy())
        aux.append(f.cpu().numpy())
    errors = []
    transitions = []
    for i, j in np.ndindex(4, 4):
        if i == j:
            continue
        slots = ledger(src.WORLDS[i])
        before = run(slots)[0]
        np.testing.assert_array_equal(before.cpu().numpy(), logits[i])
        changed = src.WORLDS[i] != src.WORLDS[j]
        for side in np.flatnonzero(changed):
            slots[:, side] = bank[:, side, src.WORLDS[j, side]]
        transitions.append((i, j, *changed))
        y, s, z, v, c, f = run(slots)
        errors.append(np.max(abs(y.cpu().numpy() - logits[j]), axis=(1, 2)))
        np.testing.assert_array_equal(c.cpu().numpy(), ctrl[j])
        np.testing.assert_array_equal(f.cpu().numpy(), aux[j])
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
        "contextLogits": np.stack(ctrl),
        "contextSignal": np.stack(aux),
        "logits": np.stack(logits),
        "signals": np.stack(signals),
        "sideLogit": np.stack(sides),
        "transitions": np.asarray(transitions),
        "restoreError": np.asarray(errors),
        "liveStep": st,
    }


def capture(net, tok, name, d, device, ids, source):
    if not np.array_equal(d["rows"], src.ROWS) or not np.array_equal(
        d["worlds"], src.WORLDS
    ):
        raise ValueError("Changed panel")
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    models = layer.restore(
        source,
        tail.width,
        d["testPhi"].shape[-1],
        (int(d["baseWidth"]), d["oldPhi"].shape[-1]),
        device,
    )
    raw = {
        "parameters": np.array([sum(p.numel() for p in m.parameters()) for m in models])
    }
    for mode, model in zip(layer.MODES, models[:3], strict=True):
        for k, v in model.state_dict().items():
            key = mode + "_" + k.replace(".", "_")
            raw["frozen_" + key] = v.cpu().numpy()
            np.testing.assert_array_equal(source[key], raw["frozen_" + key])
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
    j = src.MODELS.index(name)
    center, coef = tensors(device, d[f"center{j}"], d[f"coef{j}"])
    raw["gainParameters"] = np.array(coef.numel() + center.numel())
    models = [layer.Residual(m, center, coef).eval() for m in models]
    gain = models[0].gain(rec["h"])
    controls = layer.sources(gain)
    raw["gain"] = torch.stack([gain, *controls]).cpu().numpy()
    raw["weightDifference"] = layer.differences(gain, controls).cpu().numpy()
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
            controls,
        )
    )
    clocks.append(perf_counter() - start)
    start = perf_counter()
    check_live(tail, rec, main, d, device, raw)
    clocks.append(perf_counter() - start)
    print("live", raw["liveError"].max(), flush=True)
    start = perf_counter()
    np.testing.assert_array_equal(d["rows"][d["liveRows"], 0], np.arange(64))
    raw.update(
        influence(
            tail, tok, device, d["general"], before, raw["liveStep"][:, d["inject"]]
        )
    )
    clocks.append(perf_counter() - start)
    start = perf_counter()
    idx = d["liveRows"]
    phi = d["testPhi"]
    ledger = phi[:, :, 0, 0]
    features = read(ledger, phi[:, :, 1], d["rows"][idx])
    raw["timing"] = layer.measure(
        tail, {k: v[idx] for k, v in rec.items()}, models, *tensors(device, *features)
    )
    clocks.append(perf_counter() - start)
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
    n = 7754 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7753])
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
    source = src.io.load(root / src.base.file(7672 + j, name).name, src.PINS[7672 + j])
    raw = capture(net, tok, name, d, device, ids, source)

    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7753, 6899 + j, 7672 + j)],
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
            "layout": "World, mode, display, token. Internal and external relation-only six signs (++,+-,-+,--,+0,0+), internal episode only, combined and selective quadruples, bilinear, then external combined quadruple. contextLogits are world, intervention (unit gain, paired other domain, shifted within domain), sign, display, token. contextSignal gives their pre-tanh weighted evidence. Weight difference gives mean and max absolute gain change per display. Frozen parameters exclude the separately recorded residual. General top and KL by both relation writes, old residual and symmetric residual. Time in milliseconds per 64 cached rows by symmetric and original internal then symmetric and original external. Seconds for restore, panel, full pass audit, unrelated intervention and timing.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

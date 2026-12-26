"""R7567–68. Fit selectors on past calls and evaluate a fresh set of tools."""

import json
import sys
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memoselect_data as src
import rtm_repair_memoselect_layer as layer
import torch
from rtm_repair_memobind_prompt import prompts
from rtm_repair_memobind_run import ordered, probe
from rtm_repair_memolearn_layer import rms
from rtm_repair_memolearn_run import collect, materialize, observations, pad, tensors
from rtm_repair_memolearn_tail import Tail
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def posterior():
    # Half the development mass masks all source history. The other half
    # compares the number of mismatches across four independent probes each.
    mass = np.zeros((3, 2, 2, 2), float)
    for l, r in ((1, 7), (2, 5), (4, 4), (5, 2), (7, 1)):
        p, q = l / 20, r / 20
        history = np.array([0.5, 0.0, 0.0])
        for i, j in np.ndindex(5, 5):
            h = (
                comb(4, i)
                * p**i
                * (1 - p) ** (4 - i)
                * comb(4, j)
                * q**j
                * (1 - q) ** (4 - j)
            )
            history[0 if i == j else (1 if i < j else 2)] += h / 2
        for a, b, w in np.ndindex(2, 2, 2):
            mass[:, a, b, w] += (
                history * (p if a != w else 1 - p) * (q if b != w else 1 - q) / 10
            )
    np.testing.assert_allclose(mass.sum(), 1.0)
    return mass


def restore(d, name, device):
    out = []
    for mode in layer.MODES:
        prefix = name + "_" + mode + "_"
        net = layer.frozen.Write(
            d[prefix + "direction"].shape[1],
            d["testPhi"].shape[-1],
            d["oldPhi"].shape[-1],
        )
        state = {
            k: torch.as_tensor(d[prefix + k.replace(".", "_")])
            for k in net.state_dict()
        }
        net.load_state_dict(state, strict=True)
        out.append(net.eval().requires_grad_(False).to(device))
    return out


def train(tail, tok, device, calls, features, rows, readers):
    records, full, target, errors, texts = [], [], [], [], []
    law = posterior()
    for turn in range(3):
        order = np.roll(np.arange(3), -turn)
        lines, _, _ = materialize(tok, calls[:, order], rows)
        texts.extend(lines)
        rec, err = collect(tail, device, lines)
        errors.append(err)
        views = [
            tensors(device, *observations(features[:, order], rows, w)) for w in (0, 1)
        ]
        for a, b in np.ndindex(2, 2):
            full.append(layer.triple(views[a][0], views[b][1], views[a][2]))
            records.append(rec)
            labels = rows[:, 2, None] ^ np.arange(2)
            target.append(law[:, a, b][:, labels] / (len(rows) * 3))
    joined = {k: torch.cat([v[k] for v in records]) for k in records[0]}
    mass = tensors(device, np.concatenate(target, axis=1))[0]
    joined["replayed"] = tail.replay(joined["h"], joined["skip"], joined["aux"])
    dist = torch.cat(full)
    raw = {"law": law, "trainError": np.concatenate(errors)}
    models, means, counts = [], [], []
    for mode, reader in zip(layer.MODES, readers, strict=True):
        edit, z = layer.candidates(tail, joined, reader, dist, mode)
        model, curve, mean = layer.fit(tail, joined, edit, z, mass, mode)
        raw[mode + "Loss"] = curve.cpu().numpy()
        for k, v in model.state_dict().items():
            raw[mode + "_" + k.replace(".", "_")] = v.cpu().numpy()
        models.append(model)
        means.append(mean)
        counts.append(sum(t.numel() for t in model.parameters()))
        print("trained", mode, flush=True)
    average = torch.stack(means)
    raw["trainMean"] = average.cpu().numpy()
    raw["parameters"] = np.asarray(counts)
    if set(counts) != {320}:
        raise ValueError("Unequal selectors")
    return models, raw, texts, average[0]


def answers(tail, rec, models, readers, features, wrong_probe, mean):
    a, b, q, wrong = features
    channels, steps, values, weights, signals, audits = [], [], [], [], [], []
    for state, (u, v) in enumerate(
        (
            (a, b),
            (wrong, b),
            (b, b),
            (a, b),
            (a, wrong_probe),
            (wrong, wrong_probe),
            (a, a),
        )
    ):
        dist = layer.triple(u, v, q)
        row, choice, aux, alt = [], [], [], []
        for mode, net, gate in zip(layer.MODES, readers, models, strict=True):
            edits, z = layer.candidates(tail, rec, net, dist, mode)
            if state in (2, 6):
                ws = z.new_zeros((3, len(z), 3))
                ws[:, :, 2 if state == 2 else 1] = 1
            else:
                ws = torch.stack([gate(z, sign) for sign in layer.SIGNS])
            rendered = []
            for k, w in enumerate(ws):
                entry = layer.blend(edits, w)
                rendered.append(layer.render(tail, rec, entry, mode))
                if mode == "feedback" and k == 0:
                    if state == 0:
                        steps.append(entry)
                    channels.append(z)
                    controls = [
                        edits[:, 0],
                        layer.blend(edits, mean.expand(len(z), 3)),
                        edits.mean(1),
                    ]
                    if state in (2, 6):
                        controls = [entry] * 3
                    extra = [layer.render(tail, rec, y, mode) for y in controls]
            row.append(rendered[0])
            choice.append(ws[0])
            alt.append(torch.stack(rendered[1:]))
            aux.append(ws[1:])
        values.append(torch.stack(row + extra))
        weights.append(torch.stack(choice))
        signals.append(torch.stack(alt, 1))
        audits.append(torch.stack(aux, 1))
    tie = layer.triple(a, b, q[:, :1].expand_as(q))
    zeros = []
    for mode, net, gate in zip(layer.MODES, readers, models, strict=True):
        edits, z = layer.candidates(tail, rec, net, tie, mode)
        out = layer.render(tail, rec, layer.blend(edits, gate(z, 0)), mode)
        base = (
            torch.zeros_like(out) if mode == "direct" else tail.project(rec["replayed"])
        )
        if z.any() or edits.any() or not torch.equal(out, base):
            raise ValueError("Nonzero edit on indistinguishable choices")
        zeros.append(z.abs().amax())
    return {
        "logits": torch.stack(values),
        "weights": torch.stack(weights),
        "channels": torch.stack(channels),
        "audited": torch.stack(signals, 1),
        "auditWeights": torch.stack(audits, 1),
        "identical": torch.stack(zeros),
        "liveStep": steps[0],
    }


def live(tail, rec, main, d, device, raw):
    rows, worlds = d["liveRows"], d["liveWorld"]
    if rows.shape != (64,) or worlds.shape != rows.shape:
        raise ValueError("Changed live audit")
    logits = np.zeros((2, len(rows), 2), np.float32)
    norms = np.zeros((2, len(rows)), np.float32)
    step = tensors(device, raw["liveStep"][worlds, rows])[0]
    delta = step * rms(rec["h"][rows])
    for ix, x in batches([main[i] for i in rows]):
        for k, v in enumerate((torch.zeros_like(delta[ix]), delta[ix])):
            y, norm = tail.live(x.to(device), v)
            logits[k, ix] = y.cpu().numpy()
            norms[k, ix] = norm.cpu().numpy()
    reference = np.stack([raw["off"][rows], raw["logits"][0, 0, worlds, rows]])
    raw.update(liveLogits=logits, liveNorm=norms, liveError=np.abs(logits - reference))
    if norms[0].any() or not norms[1].any():
        raise ValueError("Missing live displacement")


def capture(net, tok, name, d, device, ids):
    tail = Tail(net, ids)
    before = general(net, tok, device, d["general"])
    start = perf_counter()
    main, asked, _, _ = prompts(tok, d)
    readers = restore(d, name, device)
    if not np.array_equal(src.ROWS, d["display"]):
        raise ValueError("Unexpected display")
    models, raw, train_texts, mean = train(
        tail, tok, device, d["train"], d["trainPhi"], d["rows"], readers
    )
    clocks = [perf_counter() - start]
    versions = [p._version for m in models + readers for p in m.parameters()]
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
    results = []
    for world in (0, 1):
        start = perf_counter()
        features = tensors(device, *ordered(d["testPhi"], src.ROWS, world))
        other = tensors(device, d["testPhi"][src.ROWS[:, 0], 1, 1 - world])[0]
        results.append(answers(tail, rec, models, readers, features, other, mean))
        clocks.append(perf_counter() - start)
    axes = {
        "logits": 2,
        "weights": 2,
        "channels": 0,
        "audited": 3,
        "auditWeights": 3,
        "identical": 0,
        "liveStep": 0,
    }
    for k, axis in axes.items():
        raw[k] = np.stack([r[k].cpu().numpy() for r in results], axis=axis)
    start = perf_counter()
    raw["name"] = probe(tail, asked, device).reshape(32, 2, 2, 2, 2)
    clocks.append(perf_counter() - start)
    print("checked", len(asked), flush=True)
    start = perf_counter()
    live(tail, rec, main, d, device, raw)
    clocks.append(perf_counter() - start)
    print("live", raw["liveError"].max(), flush=True)
    raw["seconds"] = np.array(clocks)
    if versions != [p._version for mod in models + readers for p in mod.parameters()]:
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
    n = 7567 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7566])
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
            "sources": [src.PINS[k] for k in (7566, 6899 + j)],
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
            "layout": "Training 384, main 1024, name 256. Logits by state, reader, world, row, option. States clean, wrong past, omit past, restore, wrong check, both wrong, past alone. Readers learned selector for feedback, vector, external, direct, original joint feedback, fixed mean, uniform. Weights for first four in joint, first, last order. Audited adds preferred input before state. Channels are world by state by display by branch by component. Ordinary and 2x64 live passes counted separately.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

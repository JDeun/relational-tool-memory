"""R7448/R7449. Train on three known rotations, then evaluate anonymous held-out calls."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_memolearn_data as src
import rtm_repair_memolearn_layer as layer
import torch
from rtm_repair_apimemo_run import encode_records, prompts
from rtm_repair_memolearn_tail import Tail
from rtm_repair_tagbank_run import batches
from rtm_repair_unique_run import general


def materialize(tok, runs, rows):
    _, values = encode_records(tok, runs[:, :2])
    texts, loc = prompts(tok, runs, rows, values)
    return texts, loc, values


def observations(phi, rows, world):
    if (
        world not in (0, 1)
        or phi.shape[:3] != (32, 3, 2)
        or not np.array_equal(rows, list(np.ndindex(32, 2, 2)))
    ):
        raise ValueError("Changed display or record layout")
    item, _, swap = rows.T
    query = phi[item, 2]
    ids = np.stack((swap, 1 - swap), axis=1)
    query = np.take_along_axis(query, ids[..., None], axis=1)
    return phi[item, 0, world], phi[item, 1, world], query


def tensors(device, *arrays):
    return tuple(torch.as_tensor(x, device=device, dtype=torch.float32) for x in arrays)


@torch.no_grad()
def collect(tail, device, texts):
    store = {}
    for rows, tokens in batches(texts):
        result = tail.collect(tokens.to(device))
        for k, v in result.items():
            if k not in store:
                store[k] = v.new_empty((len(texts), v.shape[1]))
            store[k][rows] = v
    out = tail.project(tail.replay(store["h"], store["skip"], store["aux"]))
    err = (store["logits"] - out).abs().amax(1)
    if err.max() > 0.003:
        raise ValueError(f"Frozen tail mismatch {err.max().item()}")
    return store, err.cpu().numpy()


def pad(texts):
    lengths = np.array(list(map(len, texts)))
    keys = np.full((len(texts), max(lengths)), -1, np.int32)
    for i, t in enumerate(texts):
        keys[i, : len(t)] = t
    return keys, lengths


def training(tail, tok, device, train, features, rows):
    # No held-out records, responses or labels are arguments to this function.
    histories, keys, targets, errors, lines = [], [], [], [], []
    for turn in range(3):
        order = np.roll(np.arange(3), -turn)
        prompts, _, _ = materialize(tok, train[:, order], rows)
        lines.extend(prompts)
        record, err = collect(tail, device, prompts)
        errors.append(err)
        for world in (0, 1):
            a, b, q = tensors(device, *observations(features[:, order], rows, world))
            keys.append(layer.Memory(a, b).read(q))
            histories.append(record)
            targets.append(rows[:, 2] ^ world)
        print("development rotation", turn, flush=True)
    joined = {k: torch.cat([r[k] for r in histories]) for k in histories[0]}
    key = torch.cat(keys)
    target = torch.as_tensor(np.concatenate(targets), device=device, dtype=torch.long)
    saved, lengths = pad(lines)
    raw = {
        "trainTokens": saved,
        "trainLengths": lengths,
        "trainTarget": target.cpu().numpy(),
    }
    params = []
    models = {}
    traces = []
    for path in ("internal", "external", "direct"):
        model, trace = layer.fit(tail, joined, key, target, path)
        models[path] = model
        params.append(sum(p.numel() for p in model.parameters()))
        traces.append(trace.cpu().numpy())
        raw.update(
            {
                path + "_" + name.replace(".", "_"): v.cpu().numpy()
                for name, v in model.state_dict().items()
            }
        )
        print("completed", path, flush=True)
    if params[0] != params[1]:
        raise ValueError("Unmatched parameters")
    raw.update(curve=np.stack(traces), parameters=np.array(params))
    return models, raw, np.concatenate(errors)


@torch.no_grad()
def evaluate(tail, tok, device, d, models):
    rows = d["rows"]
    texts, loc, values = materialize(tok, d["runs"], rows)
    rec, error = collect(tail, device, texts)
    neutral, lengths = pad(texts)
    n = len(texts)
    recorded = np.empty((2, *neutral.shape), dtype=neutral.dtype)
    logits = np.empty((13, 2, n, 2), np.float64)
    live = np.empty((2, n, 2), np.float32)
    norm = np.empty((2, n), np.float32)
    delta_norm = np.empty((2, n), np.float32)
    for world in (0, 1):
        first, second, queries = observations(d["testPhi"], rows, world)
        cosine = np.einsum(
            "nd,nd->n", (first + second) / 2, queries[:, 0] - queries[:, 1]
        )
        logits[2, world] = np.stack([cosine, -cosine], axis=1) / 2
        logits[0, world] = rec["logits"].cpu().numpy()
        a, b, q = tensors(device, first, second, queries)
        memory = layer.Memory(a, b)
        key = memory.read(q)
        for idx, path in enumerate(("direct", "external", "internal"), 3):
            pred, delta = layer.response(models[path], tail, rec, key, path)
            logits[idx, world] = pred.cpu().numpy()
        delta_norm[world] = delta.norm(dim=1).cpu().numpy()
        for indices, tokens in batches(texts):
            # Same tensor layout for text, masked and internal conditions.
            written = tokens.clone()
            for j, start in enumerate(loc[indices, :2].T):
                cols = start[:, None] + np.arange(values.shape[-1])
                written[np.arange(len(indices))[:, None], cols] = torch.as_tensor(
                    values[rows[indices, 0], j, world + 1]
                )
            recorded[world, indices] = neutral[indices]
            recorded[world, indices, : tokens.shape[1]] = written.numpy()
            logits[1, world, indices] = (
                tail.collect(written.to(device))["logits"].cpu().numpy()
            )
            pred, size = tail.live(tokens.to(device), delta[indices])
            live[world, indices] = pred.cpu().numpy()
            norm[world, indices] = size.cpu().numpy()
        # Rebuild the bank on revision, including the stored individual and spread.
        corrupt = memory.revise(
            tensors(device, d["testPhi"][rows[:, 0], 0, 1 - world])[0]
        )
        scenarios = [
            (memory, "individual"),
            (memory, "relation"),
            (memory, "ungated"),
            (corrupt, "joint"),
            (corrupt.revise(None), "joint"),
            (corrupt.revise(a), "joint"),
            (layer.Memory(a, None), "joint"),
        ]
        for idx, (bank, mode) in enumerate(scenarios, 6):
            path = "ungated" if mode == "ungated" else "internal"
            z = bank.read(q, "joint" if mode == "ungated" else mode)
            logits[idx, world] = (
                layer.response(models["internal"], tail, rec, z, path)[0].cpu().numpy()
            )
        print("held-out world", world, flush=True)
    return {
        "logits": logits,
        "live": live,
        "norm": norm,
        "deltaNorm": delta_norm,
        "neutral": neutral,
        "written": recorded,
        "loc": loc,
        "values": values,
        "tokens": lengths,
    }, error


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7448 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7447])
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
    tail = Tail(net, ids)
    versions = [t._version for t in net.parameters()]
    before = general(net, tok, device, d["general"])
    models, raw, e1 = training(tail, tok, device, d["train"], d["trainPhi"], d["rows"])
    evaluation, e2 = evaluate(tail, tok, device, d, models)
    raw.update(evaluation)
    # The non-tool route has no bank and therefore no edit.
    after = general(net, tok, device, d["general"])
    raw.update(
        replayError=np.concatenate((e1, e2)),
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [t._version for t in net.parameters()] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed model or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7447, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "trainSeed": layer.SEED,
            "steps": layer.STEPS,
            "forwardRows": {
                "train": 384,
                "neutral": 128,
                "text": 256,
                "live": 256,
                "ordinary": 48,
            },
            "forwardTokens": {
                "train": int(raw["trainLengths"].sum()),
                "neutral": int(raw["tokens"].sum()),
                "text": 2 * int(raw["tokens"].sum()),
                "live": 2 * int(raw["tokens"].sum()),
                "ordinary": 2 * sum(len(tok(str(t)).input_ids) for t in d["general"]),
            },
            "layout": "Logits [method,world,display,A/B]. Masked, text, cosine, learned direct, external, inside, individual, pooled, ungated, damaged past, probe only, restored, past only. Curves, parameters and weight prefixes internal/external/direct. Shared neutral cache, gradients only through frozen final token for inside.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

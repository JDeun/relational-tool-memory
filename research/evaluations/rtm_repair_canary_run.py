"""R6934/35. Write the cache intervention into the final request token."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_canary_data as src
import rtm_repair_canary_layer as layer
import rtm_repair_slotread_data as archive
import rtm_repair_slotread_run as before
import torch

io, PINS = src.io, src.PINS


def positions(tok, prompts, tokens):
    pair = before.prev.positions(tok, prompts, tokens)
    third = []
    for i, (p, ids) in enumerate(zip(prompts, tokens, strict=True)):
        end = len("\n".join(p.splitlines()[:3]))
        offsets = before.prev._offsets(tok, str(p), ids)
        found = [j for j, (a, b) in enumerate(offsets) if a < end <= b]
        if len(found) != 1 or not pair[i, 1] < found[0] < len(ids) - 1:
            raise ValueError("Missing request marker")
        third.append(found[0])
    return torch.cat([pair, torch.tensor(third)[:, None]], 1)


def write(net, tok, ids, prompts, device, adapter, ledger, head=None):
    out = {}
    seen = []
    for idx, tokens in before.checkpoint.batches(tok, prompts):
        loc = positions(tok, prompts[idx], tokens).to(device)
        signs, delta = ledger(idx, adapter)
        raw = before.forward(net, ids, tokens.to(device), loc, delta, head, signs)
        for k in ("hidden", "score") if head is not None else ("hidden",):
            if k not in out:
                out[k] = np.empty((len(prompts), *raw[k].shape[1:]), raw[k].dtype)
            out[k][idx] = raw[k]
        seen.extend(idx)
    np.testing.assert_array_equal(np.sort(seen), np.arange(len(prompts)))
    return out


def evidence(net, tok, ids, data, device, adapter, tic):
    out = {}
    ledger = layer.Evidence(adapter.unit).to(device)
    ledger.load(layer.rows(48))
    raw = write(
        net, tok, ids, np.repeat(data["learn"].ravel(), 8), device, adapter, ledger
    )
    params = layer.fit(raw["hidden"], data["train"], data["mean"])
    head = before.Readout(*params).to(device)
    print("training", round(perf_counter() - tic, 2), flush=True)
    for name, x in zip(("Center", "Scale", "Weight"), params, strict=True):
        out["cue" + name] = x
    out["cueTrain"] = raw["hidden"]
    keys = layer.rows(64, data["receipt"])
    np.testing.assert_array_equal(keys, layer.rows(64))
    ledger.load(keys)
    live = write(
        net,
        tok,
        ids,
        np.repeat(data["prompt"].ravel(), 8),
        device,
        adapter,
        ledger,
        head,
    )
    out["cue"] = live["hidden"]
    out["cueScore"] = live["score"]
    print("cue", round(perf_counter() - tic, 2), flush=True)
    # Alternate assignment, orientation and receipt in blocks of 1, 2, 4.
    i = np.arange(64)
    indices = i * 16 + i % 8
    key = keys[indices].copy()
    ledger.load(key)
    snapshots = []
    outputs = []
    for change in (None, -key[:, 2], key[:, 2]):
        if change is not None:
            ledger.replace(change)
        snapshots.append(ledger.record.cpu().numpy().copy())
        outputs.append(
            write(net, tok, ids, data["prompt"][:, 0], device, adapter, ledger, head)[
                "score"
            ]
        )
    out.update(physicalScore=np.stack(outputs), physicalState=np.stack(snapshots))
    return out


def run(name, path, root, out, device="cuda"):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6934 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6933])
    old = io.load(root / src.old.file(6899 + j, name).name, PINS[6899 + j])
    prior = root / archive.file(6911 + j, name).name
    fitted = io.load(prior, PINS[6911 + j])
    meta = json.loads(prior.read_text())
    net, tok, rev, mapped = before.checkpoint.reader(name, path, out)
    ids, prefix = before.checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
        or before.prev.base.block(net) != meta["block"]
        or data["prompt"].shape != (64, 2)
    ):
        raise ValueError("Changed backbone or tasks")
    net.to(device)
    adapter = before.StatusAdapter(old["coef"], src.old.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), old["unit"])
    versions = [p._version for p in net.parameters()]
    original = before.ordinary(net, tok, device)
    text = data["prompt"].ravel()
    signs = np.tile(src.SIGNS[1:3], (len(text), 1))
    result = evidence(net, tok, ids, data, device, adapter, tic)
    for k in ("inside", "direct", "literal"):
        head = before.Readout(
            *(fitted[k + v] for v in ("Center", "Scale", "Weight"))
        ).to(device)
        if k == "direct":
            h = before.collect(net, tok, ids, text, device)["hidden"]
            value = (
                head(
                    torch.from_numpy(np.repeat(h, 2, axis=0)).to(device),
                    torch.from_numpy(signs).to(device),
                )
                .cpu()
                .numpy()
            )
            result[k] = h.reshape(64, 2, -1)
        else:
            p = np.repeat(text, 2)
            if k == "literal":
                p = np.array(
                    [src.old.literal(t, s) for t, s in zip(p, signs, strict=True)]
                )
            captured = before.collect(
                net,
                tok,
                ids,
                p,
                device,
                adapter if k == "inside" else None,
                signs,
                head,
            )
            result[k] = captured["hidden"].reshape(64, 2, 2, -1)
            value = captured["score"]
        result[k + "Score"] = value.reshape(64, 2, 2)
        print(k, round(perf_counter() - tic, 2), flush=True)
    after = before.ordinary(net, tok, device)
    result["routeLogits"] = before.collect(
        net, tok, ids, data["route"].ravel(), device
    )["logits"].reshape(64, 2, 2)
    result.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameter mutation or nonfinite state")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[x] for x in (6933, 6899 + j, 6911 + j)],
            "name": name,
            "block": meta["block"],
            "ids": ids,
            "prefix": prefix,
            "revision": rev,
            "device": device,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "seconds": perf_counter() - tic,
            "forwardRows": {
                "inside": 256,
                "direct": 128,
                "literal": 256,
                "route": 128,
                "ordinary": 12,
                "cueTrain": 768,
                "cue": 1024,
                "physical": 192,
            },
            "layout": "The additional receipt writes use the order ticket, display, d, u, z with negative before positive. Controls reuse R6911/12 weights. Physical correction on one display per ticket.",
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])

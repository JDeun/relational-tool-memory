"""R6949/50. Read a two-coordinate trace after two transformer blocks."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_canary_layer as layer
import rtm_repair_canary_run as source
import rtm_repair_relaytest_data as src
import rtm_repair_slotread_run as before
import torch

io, PINS = src.io, src.PINS


def adjust(slot, proposed, axes, mode):
    """Change only the evidence plane within an 8% relative norm budget."""
    if mode not in ("project", "add", "off", "blank"):
        raise ValueError("Unknown write mode")
    if mode in ("off", "blank"):
        return torch.zeros_like(slot)
    if mode == "add":
        return proposed
    current = torch.nn.functional.normalize(slot.float(), dim=-1)
    delta = proposed - (current @ axes.T) @ axes
    return delta * (0.08 / delta.norm(dim=-1, keepdim=True).clamp_min(0.08))


@torch.no_grad()
def capture(net, tok, ids, prompts, device, adapter, ledger, mode):
    block = before.prev.base.block(net)
    layers = net.model.language_model.layers
    raw = {}
    seen = []

    def batch(idx, tokens):
        loc = source.positions(tok, prompts[idx], tokens).to(device)
        rows = torch.arange(len(idx), device=device)
        record = {}

        def write(mod, args):
            x = args[0]
            original = x[rows[:, None], loc]
            _, deltas = ledger(idx, adapter)
            third = adjust(original[:, 2], deltas[:, 2], ledger.axes, mode)
            deltas[:, 2] = third
            if mode == "blank":
                deltas.zero_()
            values = (original + original.norm(dim=-1, keepdim=True) * deltas).to(
                x.dtype
            )
            change = (values[:, 2].float() - original[:, 2].float()).norm(
                dim=-1
            ) / original[:, 2].float().norm(dim=-1)
            record["Change"] = change
            result = x.clone()
            result[rows[:, None], loc] = values
            return (result, *args[1:])

        def observe(mod, args):
            if "Plane" in record:
                raise ValueError("Repeated observation")
            if args[0].shape[:2] != tokens.shape:
                raise ValueError("Shared layers discarded the request span")
            h = args[0][rows, loc[:, 2]].float()
            record["Plane"] = torch.nn.functional.normalize(h, dim=-1) @ ledger.axes.T

        with (
            layers[block].register_forward_pre_hook(write),
            layers[block + 2].register_forward_pre_hook(observe),
        ):
            # An integer 1 can trim all positions except the last at the
            # first KV-sharing layer. Tensor indexing selects the identical
            # final LM-head token while retaining the intermediate span.
            shared = getattr(
                net.model.language_model, "first_kv_shared_layer_idx", len(layers)
            )
            keep = (
                torch.tensor([tokens.shape[1] - 1], device=device)
                if block + 2 >= shared
                else 1
            )
            r = before.forward(net, ids, tokens.to(device), keep=keep)
        if set(record) != {"Change", "Plane"}:
            raise ValueError("Missing write or observation")
        return {
            "Hidden": r["hidden"],
            **{k: x.cpu().numpy() for k, x in record.items()},
        }

    for idx, tokens in before.checkpoint.batches(tok, prompts):
        for k, val in batch(idx, tokens).items():
            if k not in raw:
                raw[k] = np.empty((len(prompts), *val.shape[1:]), dtype=val.dtype)
            raw[k][idx] = val
        seen.extend(idx)
    np.testing.assert_array_equal(np.sort(seen), np.arange(len(prompts)))
    if raw["Change"].max() > (0.080001 if mode in ("add", "project") else 0.0):
        raise ValueError("Excessive evidence change")
    return raw


def measure(net, tok, ids, data, device, adapter, tic, reverse=False):
    out = {}
    ledger = layer.Evidence(adapter.unit).to(device)
    keys = layer.rows(64, data["receipt"])
    np.testing.assert_array_equal(keys, layer.rows(64))
    for mode, stride in (("project", 1), ("add", 1), ("off", 4), ("blank", 8)):
        if reverse and mode == "project":
            continue
        ledger.load(keys[::stride].copy())
        prompts = np.repeat(data["prompt"].ravel(), 8 // stride)
        raw = capture(net, tok, ids, prompts, device, adapter, ledger, mode)
        out.update({mode + k: v for k, v in raw.items()})
        print(mode, round(perf_counter() - tic, 2), flush=True)

    i = np.arange(64)
    first = i * 16 + i % 8
    selected = np.column_stack([first, first ^ (14 if reverse else 12)]).ravel()
    ledger.load(keys[selected])
    records = []
    snapshots = []
    for state in (None, -keys[selected, 2], keys[selected, 2]):
        if state is not None:
            ledger.replace(state)
        records.append(ledger.record.cpu().numpy().copy())
        snapshots.append(
            capture(
                net,
                tok,
                ids,
                data["prompt"].ravel(),
                device,
                adapter,
                ledger,
                "add" if reverse else "project",
            )
        )
    out["physicalState"] = np.stack(records)
    for key in snapshots[0]:
        out["physical" + key] = np.stack([item[key] for item in snapshots])
    out["axes"] = ledger.axes.cpu().numpy()
    return out


def run(name, path, root, out, device="cuda", *, study=src, start=6948, reverse=False):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = start + 1 + j
    dest = out / study.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / study.DEST.name, PINS[start])
    parent = src.base.old
    p = root / parent.file(6899 + j, name).name
    old = io.load(p, PINS[6899 + j])
    meta = json.loads(p.read_text())
    net, tok, rev, mapped = before.checkpoint.reader(name, path, out)
    ids, prefix = before.checkpoint.alternatives(tok)
    block = before.prev.base.block(net)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
        or block != meta["block"]
        or data["prompt"].shape != (64, 2)
    ):
        raise ValueError("Changed model or prompts")
    net.to(device)
    adapter = before.StatusAdapter(old["coef"], parent.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), old["unit"])
    versions = [p._version for p in net.parameters()]
    original = before.ordinary(net, tok, device)
    result = measure(net, tok, ids, data, device, adapter, tic, reverse)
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
            "registration": study.REG,
            "sources": [PINS[x] for x in (start, 6899 + j)],
            "name": name,
            "block": block,
            "read": block + 2,
            "ids": ids,
            "prefix": prefix,
            "revision": rev,
            "device": device,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "seconds": perf_counter() - tic,
            "forwardRows": {
                **({} if reverse else {"project": 1024}),
                "add": 1024,
                "off": 256,
                "blank": 128,
                "route": 128,
                "ordinary": 12,
                "physical": 384,
            },
            "layout": "Flat ticket, order, d, u, z as R6933. Off omits u,z and blank omits d,u,z. Plane after two blocks and hidden at the LM head. Both orders replayed for each of three physical states."
            + (
                " Physical replay uses additive writes with both signs negated in the second display."
                if reverse
                else ""
            ),
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])

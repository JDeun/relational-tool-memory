"""R6911/12. Score a display through the memory write and attached readout."""

import json
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_failure_log_read as checkpoint
import rtm_repair_dispatch_run as prev
import rtm_repair_slotread_data as src
import torch
from rtm_repair_dispatch_layer import StatusAdapter
from rtm_repair_slotread_layer import Readout, exercise, fit

io, PINS = src.io, src.PINS


@torch.no_grad()
def ordinary(net, tok, device):
    from rtm_trust_local_qwen import ORDINARY

    return torch.cat(
        [
            net(
                input_ids=tok(p, return_tensors="pt").input_ids.to(device),
                use_cache=False,
                logits_to_keep=1,
            )
            .logits[:, -1]
            .cpu()
            .clone()
            for p in ORDINARY
        ]
    )


@torch.no_grad()
def forward(
    net, ids, tokens, location=None, delta=None, readout=None, signs=None, *, keep=1
):
    result = {}

    def write(layer, args):
        x = args[0]
        ix = torch.arange(len(x), device=x.device)[:, None]
        slot = x[ix, location]
        z = x.clone()
        z[ix, location] = slot + slot.norm(dim=-1, keepdim=True) * delta
        result["writes"] = result.get("writes", 0) + 1
        return (z, *args[1:])

    def read(layer, args):
        h = args[0][:, -1]
        if "hidden" in result:
            raise ValueError("Duplicate read")
        result["hidden"] = h.detach().clone()
        if readout is not None:
            result["score"] = readout(h, signs)

    with ExitStack() as scope:
        if delta is not None:
            layer = net.model.language_model.layers[prev.base.block(net)]
            scope.enter_context(layer.register_forward_pre_hook(write))
        scope.enter_context(net.lm_head.register_forward_pre_hook(read))
        out = net(input_ids=tokens, use_cache=False, logits_to_keep=keep)
        result["logits"] = out.logits[:, -1, ids]
    if result.pop("writes", 0) != int(delta is not None) or "hidden" not in result:
        raise ValueError("Write/read hooks did not run as requested")
    return {k: v.cpu().numpy() for k, v in result.items()}


def collect(net, tok, ids, text, device, adapter=None, signs=None, readout=None):
    if adapter is not None and signs is None:
        raise ValueError("Missing signs")
    text = np.asarray(text)
    record = {}
    seen = []
    for idx, tokens in checkpoint.batches(tok, text):
        loc = (
            prev.positions(tok, text[idx], tokens).to(device)
            if adapter is not None
            else None
        )
        s = None if signs is None else torch.as_tensor(signs[idx], device=device)
        change = None if adapter is None else adapter(s)
        row = forward(net, ids, tokens.to(device), loc, change, readout, s)
        for k, v in row.items():
            if k not in record:
                record[k] = np.empty((len(text), *v.shape[1:]), dtype=v.dtype)
            record[k][idx] = v
        seen.extend(idx)
    np.testing.assert_array_equal(np.sort(seen), np.arange(len(text)))
    return record


def capture(net, tok, ids, text, device, adapter, train, tic):
    data = {}
    for mode in ("inside", "direct", "literal"):
        pieces = []
        coeff = None
        for part in (0, 1):
            p = text[48 * part : 48 * (part + 1)].ravel()
            signs = np.tile(src.SIGNS[1:3], (len(p), 1))
            repeated = np.repeat(p, 2)
            if mode == "literal":
                repeated = np.asarray(
                    [
                        src.old.literal(t, s)
                        for t, s in zip(repeated, signs, strict=True)
                    ]
                )
            head = None if part == 0 else Readout(*coeff).to(device)
            if mode == "direct":
                h = collect(net, tok, ids, p, device)["hidden"]
                h = np.repeat(h, 2, axis=0)
                if part:
                    data[mode + "Score"] = (
                        head(
                            torch.from_numpy(h).to(device),
                            torch.from_numpy(signs).to(device),
                        )
                        .cpu()
                        .numpy()
                        .reshape(48, 2, 2)
                    )
            else:
                raw = collect(
                    net,
                    tok,
                    ids,
                    repeated,
                    device,
                    adapter if mode == "inside" else None,
                    signs,
                    head,
                )
                h = raw["hidden"]
                if part:
                    data[mode + "Score"] = raw["score"].reshape(48, 2, 2)
            h = h.reshape(48, 2, 2, -1)
            if part == 0:
                coeff = fit(h, train)
                for k, v in zip(("Center", "Scale", "Weight"), coeff, strict=True):
                    data[mode + k] = v
            pieces.append(h)
            print(mode, part, len(h), round(perf_counter() - tic, 2), flush=True)
        panel = np.concatenate(pieces)
        data[mode] = panel[:, :, 0] if mode == "direct" else panel
    return data


def run(name, path, root, out, device="cuda"):
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = 6911 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = io.load(root / src.DEST.name, PINS[6910])
    oldpath = root / src.old.file(6899 + j, name).name
    ref = io.load(oldpath, PINS[6899 + j])
    meta = json.loads(oldpath.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    ids, prefix = checkpoint.alternatives(tok)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or ids != meta["ids"]
        or prev.base.block(net) != meta["block"]
        or data["train"].shape != (48,)
    ):
        raise ValueError("Changed backbone or missing training records")
    net.to(device)
    adapter = StatusAdapter(ref["coef"], src.old.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), ref["unit"])
    versions = [p._version for p in net.parameters()]
    before = ordinary(net, tok, device)
    print("loaded", name, device, round(perf_counter() - tic, 2), flush=True)
    panel = capture(net, tok, ids, data["prompt"], device, adapter, data["train"], tic)
    panel["routeLogits"] = collect(net, tok, ids, data["route"].ravel(), device)[
        "logits"
    ].reshape(48, 2, 2)
    print("route", round(perf_counter() - tic, 2), flush=True)
    m, original, wrong = exercise(data["flip"])
    head = Readout(*(panel["inside" + k] for k in ("Center", "Scale", "Weight"))).to(
        device
    )
    states = []
    scores = []
    for edit in (None, wrong, original):
        if edit is not None:
            m.replace(36, edit)
        state = m().numpy()
        live = collect(
            net, tok, ids, data["prompt"][48:, 0], device, adapter, state, head
        )
        states.append(state)
        scores.append(live["score"])
    after = ordinary(net, tok, device)
    panel.update(
        physicalState=np.stack(states),
        physicalScore=np.stack(scores),
        physicalStrong=m.strong.numpy(),
        ordinaryError=(before - after).abs().amax(-1).numpy(),
        ordinaryFirst=before.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in panel.values()
    ):
        raise ValueError("Parameter mutation or nonfinite state")
    io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [PINS[6910], PINS[6899 + j]],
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
                "inside": [192, 192],
                "direct": [96, 96],
                "literal": [192, 192],
                "route": [0, 96],
                "correction": [0, 144],
                "ordinary": [0, 12],
            },
            "layout": "Last token pre-head features. Training then evaluation, two orders, displayed (-,+) and (+,-) except direct which shares one hidden state per order. Live correction has before, incorrect, restored in first order. Direct and literal train separate matched heads.",
        },
        panel,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])

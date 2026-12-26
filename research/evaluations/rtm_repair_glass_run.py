"""R6989/90. Read separate and shared evidence coordinates on the same prompts."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_anchorkey_run as runner
import rtm_repair_dispatch_data as parent
import rtm_repair_glass_layer as layer
import rtm_repair_slotread_run as before
import torch
from rtm_repair_canary_layer import rows


@torch.no_grad()
def route(net, tok, ids, text, device):
    """Read the shorter, unmarked operation selector with no hooks installed."""
    logits = np.empty((len(text), 2), dtype=np.float32)
    lengths = np.zeros(len(text), dtype=np.int64)
    for idx, tokens in before.checkpoint.batches(tok, text):
        if lengths[idx].any():
            raise ValueError("Repeated selector")
        lengths[idx] = tokens.shape[1]
        output = net(input_ids=tokens.to(device), use_cache=False, logits_to_keep=1)
        logits[idx] = output.logits[:, -1, ids].float().cpu().numpy()
    if not lengths.all():
        raise ValueError("Missing selector")
    return logits, lengths


def capture(net, tok, ids, prompts, device, adapter, ledger, mode):
    raw, lengths = runner.capture(net, tok, ids, prompts, device, adapter, ledger, mode)
    status, request = ledger.bounds(mode, adapter)
    for key, expected in (("StatusChange", status), ("Change", request)):
        if not 0 <= expected <= 0.08:
            raise ValueError("Excessive write budget")
        np.testing.assert_allclose(
            raw[key], expected, rtol=0, atol=1e-6 if expected else 0
        )
    return raw, lengths


def measure(
    net, tok, ids, data, device, adapter, tic, *, physical="split", modes=layer.MODES
):
    if (
        physical not in ("split", "shared")
        or physical not in modes
        or len(set(modes)) != len(modes)
        or not set(modes).issubset(layer.MODES)
    ):
        raise ValueError("Invalid capture modes or unmatched correction")
    split = layer.GlassMemory(adapter.unit, split=True).to(device)
    shared = layer.GlassMemory(adapter.unit, split=False).to(device)
    out = {"axes": shared.axes.cpu().numpy(), "splitAxes": split.axes.cpu().numpy()}
    basis = np.concatenate([out["axes"], out["splitAxes"]]).astype(float)
    np.testing.assert_allclose(basis @ basis.T, np.eye(4), rtol=0, atol=1e-6)
    signs = rows(64, data["receipt"])
    np.testing.assert_array_equal(signs, rows(64))
    prompts = data["prompt"].ravel()
    for mode in modes:
        ledger = shared if mode == "shared" else split
        stride = {"status": 4, "blank": 8}.get(mode, 1)
        repeat = 8 // stride
        ledger.load(signs[::stride].copy())
        raw, lengths = capture(
            net, tok, ids, np.repeat(prompts, repeat), device, adapter, ledger, mode
        )
        out.setdefault("promptTokens", lengths[::repeat].copy())
        np.testing.assert_array_equal(lengths, np.repeat(out["promptTokens"], repeat))
        out.update({mode + k: v for k, v in raw.items()})
        print(mode, round(perf_counter() - tic, 2), flush=True)

    i = np.arange(64)
    first = i * 16 + i % 8
    selected = np.column_stack([first, first ^ 14]).ravel()
    ledger = {"split": split, "shared": shared}[physical]
    ledger.load(signs[selected])
    snapshots = []
    for state in (None, -signs[selected, 2], signs[selected, 2]):
        if state is not None:
            ledger.replace(state)
        raw, lengths = capture(
            net, tok, ids, prompts, device, adapter, ledger, physical
        )
        np.testing.assert_array_equal(lengths, out["promptTokens"])
        raw["State"] = ledger.record.cpu().numpy().copy()
        snapshots.append(raw)
    for k in snapshots[0]:
        out["physical" + k] = np.stack([s[k] for s in snapshots])
    out["routeLogits"], out["routeTokens"] = route(
        net, tok, ids, data["route"].ravel(), device
    )
    return out


def run(
    name,
    path,
    root,
    out,
    device="cuda",
    *,
    source=None,
    start=6988,
    physical="split",
    modes=layer.MODES,
    panels=1,
):
    if source is None:
        import rtm_repair_glass_data as source
    src = source
    from rtm_trust_local_qwen import ORDINARY

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    tic = perf_counter()
    j = src.MODELS.index(name)
    n = start + 1 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    data = src.io.load(root / src.DEST.name, src.PINS[start])
    shape = (64, 2) if panels == 1 else (panels, 64, 2)
    if (
        panels < 1
        or data["prompt"].shape != shape
        or data["route"].shape != shape
        or data["receipt"].shape != (64, 2, 2)
    ):
        raise ValueError("Invalid prompt panels or shared receipts")
    p = root / parent.file(6899 + j, name).name
    old = src.io.load(p, src.PINS[6899 + j])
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
    ):
        raise ValueError("Changed model or prompts")
    net.to(device)
    adapter = before.StatusAdapter(old["coef"], parent.SCALE[j]).to(device)
    np.testing.assert_array_equal(adapter.unit.cpu().numpy(), old["unit"])
    versions = [p._version for p in net.parameters()]
    original = before.ordinary(net, tok, device)
    captures = []
    for prompt, selector in zip(
        data["prompt"].reshape(panels, 64, 2),
        data["route"].reshape(panels, 64, 2),
        strict=True,
    ):
        panel = {"prompt": prompt, "route": selector, "receipt": data["receipt"]}
        captures.append(
            measure(
                net,
                tok,
                ids,
                panel,
                device,
                adapter,
                tic,
                physical=physical,
                modes=modes,
            )
        )
    result = (
        captures[0]
        if panels == 1
        else {k: np.stack([c[k] for c in captures]) for k in captures[0]}
    )
    after = before.ordinary(net, tok, device)
    result.update(
        ordinaryError=(original - after).abs().amax(-1).numpy(),
        ordinaryFirst=original.argmax(-1).numpy(),
        ordinaryLast=after.argmax(-1).numpy(),
    )
    if versions != [p._version for p in net.parameters()] or not all(
        np.isfinite(x).all() for x in result.values()
    ):
        raise ValueError("Parameter mutation or nonfinite state")
    counts = {m: panels * result[m + "Logits"].shape[-2] for m in modes}
    counts["physical"] = 3 * result["promptTokens"].size
    tokens = {
        m: int(result["promptTokens"].sum()) * (size // result["promptTokens"].size)
        for m, size in counts.items()
    }
    counts.update(route=result["routeTokens"].size, ordinary=2 * len(ORDINARY))
    tokens.update(
        route=int(result["routeTokens"].sum()),
        ordinary=2 * sum(len(tok(p).input_ids) for p in ORDINARY),
    )
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[x] for x in (start, 6899 + j)],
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
            "forwardRows": counts,
            "forwardTokens": tokens,
            "axisSeed": layer.SEED,
            "physicalMode": physical,
            "layout": (
                "Flat ticket, order, d, u, z. Status omits u,z. Blank and short route omit d,u,z. Plane after two blocks uses axes for shared and splitAxes otherwise. StatusChange covers both candidate slots, Change the request. Physical steps original, z reversed, restored."
                if panels == 1
                else f"Leading dimension of {panels} panels in input order except for ordinary probes bracketing the full run. Flat ticket, order, d, u, z. Blank and route omit d,u,z. Plane after two blocks uses axes for shared and splitAxes otherwise. Physical steps original, z reversed, restored. Forward counts sum over panels."
            ),
        },
        result,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), *sys.argv[5:])

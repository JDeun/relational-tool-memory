"""R7982/83. Frozen transfer with forced general checks for every gate action."""

import json
import sys
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memotransfercheck_run as transfer
import torch

r, PATHS = transfer.r, transfer.PATHS


@torch.no_grad()
def masked_control(tail, base, after, reader, d, raw, device):
    """Apply each eligible drop to the same records, profiles and displays."""
    keys = r.tensor(d["testKey"], device).reshape(-1, 3, 19)
    rows = torch.as_tensor(raw["controlRows"], device=device)
    results = []
    for slot in (0, 1):
        model = partial(reader, drop=slot)
        control = r.general(tail, base, after, model, keys, rows, device)
        if control.shape != (3, 2, 120, 4):
            raise ValueError("Unexpected general panel dimensions")
        # Disabled differences and original tokens must still describe the
        # frozen backbone. Only the forced distribution may differ by action.
        np.testing.assert_array_equal(control[..., ::2], raw["control"][..., ::2])
        results.append(control)
    return np.stack(results)


@torch.no_grad()
def capture(tail, tok, d, weights, device):
    np.testing.assert_array_equal(d["profiles"], r.src.TRUST)
    lines = r.tokenize(tok, d["testText"].ravel())
    general = r.tokenize(tok, d["general"])
    if (len(lines), len(general)) != (1024, 120):
        raise ValueError("Unexpected transfer panel")
    models, raw = transfer.restore(weights, tail.width, device)
    params = [w for net in models.values() for w in net.parameters()]
    versions = [w._version for w in params]
    base, err = r.collect(tail, device, general)
    print("restored", len(models), "frozen readers", flush=True)
    raw = r.evaluate_panel(
        tail,
        tok,
        d,
        device,
        lines,
        general,
        base,
        err,
        models,
        raw,
        diagnostics=transfer.previous.drops,
    )
    after, _ = r.collect(tail, device, general)
    raw["maskedControl"] = masked_control(
        tail, base, after, models["internal"], d, raw, device
    )
    if versions != [w._version for w in params]:
        raise ValueError("Changed reader parameters")
    raw["channelNorm"] = raw.pop("gate")
    raw["dropLogits"] = raw["dropLogits"].reshape(3, 64, 2, 2, 2, 2, 3, 2)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    import rtm_repair_memogatehold_data as src

    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 7982 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[7981])
    prior = root / transfer.previous.src.file(7946 + j, name).name
    weights = src.io.load(prior, src.PINS[7946 + j])
    info = json.loads(prior.read_text())
    dispatch = root / f"rtm-autoresearch-{6899 + j}-prefix-repair-dispatch-{name}.json"
    src.io.load(dispatch, src.PINS[6899 + j])
    reference = json.loads(dispatch.read_text())
    net, tok, rev, mapped = r.checkpoint.reader(name, path, out)
    ids, prefix = r.checkpoint.alternatives(tok)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or tuple(info["readers"]) != (*PATHS, "disabled")
        or any(
            meta["name"] != name
            or meta["revision"] != rev
            or meta["ids"] != ids
            or meta["prefix"] != prefix
            for meta in (reference, info)
        )
    ):
        raise ValueError("Unexpected frozen model, readers or candidate tokens")
    net.to(device)
    params = list(net.parameters())
    versions = [t._version for t in params]
    raw = capture(r.Tail(net, ids), tok, d, weights, device)
    if versions != [t._version for t in params] or not all(
        np.isfinite(x).all() for x in raw.values()
    ):
        raise ValueError("Changed backbone parameters or nonfinite trace")
    src.io.save(
        dest,
        {
            "run": n,
            "registration": src.REG,
            "sources": [src.PINS[k] for k in (7981, 7946 + j, 6899 + j)],
            "name": name,
            "device": device,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "revision": rev,
            "ids": ids,
            "prefix": prefix,
            "mapped": mapped,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "readers": (*PATHS, "disabled"),
            "layout": "R7981 tools with frozen R7946/47 readers, no training. Same R7967/68 live interventions, restoration traces and controls. maskedControl axes are dropped slot (old, recent), profile, display, prompt and disabled error, forced KL, original top, forced top.",
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

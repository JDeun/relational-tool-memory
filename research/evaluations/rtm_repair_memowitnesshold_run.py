"""R8003/04. Frozen-context recheck with separate joint correction."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memotransfercheck_run as transfer
import rtm_repair_memowitnesshold_layer as layer
import torch

r, PATHS = transfer.r, transfer.PATHS


@torch.no_grad()
def capture(tail, tok, d, weights, device):
    np.testing.assert_array_equal(d["profiles"], r.src.TRUST)
    lines = r.tokenize(tok, d["testText"].ravel())
    prompts = r.tokenize(tok, d["general"])
    models, raw = transfer.restore(weights, tail.width, device)
    params = [v for m in models.values() for v in m.parameters()]
    versions = [v._version for v in params]
    if len(lines) != 1024 or len(prompts) != 120:
        raise ValueError("Changed input size")
    rows = d["rows"]
    subset = [lines[i] for i in rows]
    base, base_err = r.collect(tail, device, prompts)
    rec, err = r.collect(tail, device, lines)
    keys = r.tensor(d["testKey"], device).reshape(1024, 3, 19)
    repeated = r.expand(rec)
    trust = r.profiles(keys, device)
    original = keys.repeat(3, 1, 1)
    print("original states", len(lines), rec["h"].dtype, flush=True)
    outputs = []
    times = []
    for slot, idx in enumerate(d["flip"]):
        ix = torch.as_tensor(idx, device=device)
        other = keys[ix].repeat(3, 1, 1)
        signs = torch.as_tensor(
            d["witness"][..., slot].reshape(-1).repeat(2), device=device
        ).repeat(3)
        start = r.clock(device)
        # Chunk to bound activation memory in the final feed-forward layer.
        parts = []
        for u in range(0, len(original), 256):
            s = slice(u, u + 256)
            parts.append(
                layer.measure(
                    tail,
                    {k: v[s] for k, v in repeated.items()},
                    models,
                    original[s],
                    other[s],
                    trust[s],
                    signs[s],
                )
            )
        out = {k: torch.cat([q[k] for q in parts], 0) for k in parts[0]}
        times.append(r.clock(device) - start)
        delta = out.pop("delta")
        bound = (delta.abs() / layer.rms(repeated["h"])[:, None]).amax(-1)
        if bound.max() > 0.025001:
            raise ValueError("Exceeded displacement limit")
        out["bound"] = bound
        res = {
            k: v.reshape(3, 1024, *v.shape[1:]).cpu().numpy() for k, v in out.items()
        }
        lives = []
        for c in range(3):
            step = delta.reshape(3, 1024, 3, -1)[:, rows, c]
            y, _ = r.live_check(tail, subset, step, device)
            lives.append(y.cpu().numpy())
        res["live"] = np.stack(lives, 2)
        expected = res["step"][:, rows][:, :, :, 0]
        res["liveError"] = abs(res["live"] - expected).max(-1)
        if res["liveError"].max() > 0.003:
            raise ValueError("Live mismatch")
        print("slot", slot, "live error", res["liveError"].max(), flush=True)
        outputs.append(res)
    for k in outputs[0]:
        raw[k] = np.stack([item[k] for item in outputs])
    # Restore the original write in a separate full-model invocation.
    reader = models["internal"]
    delta = reader(tail, repeated, original, trust)[1].reshape(3, 1024, -1)
    raw["restored"] = (
        r.live_check(tail, subset, delta[:, rows], device)[0].cpu().numpy()
    )
    raw["restoreError"] = abs(
        raw["restored"] - raw["endpoint"][0][:, rows][:, :, 0, 0]
    ).max(-1)
    if raw["restoreError"].max() > 0.003:
        raise ValueError("Original not restored")
    after, post = r.collect(tail, device, prompts)
    controls = []
    indices = torch.as_tensor(2 * ((np.arange(120) * 37) % 512), device=device)
    for s, idx in enumerate(d["flip"]):
        signs = torch.as_tensor(
            d["witness"][..., s].reshape(-1).repeat(2), device=device
        )
        variants = layer.blends(keys, keys[torch.as_tensor(idx, device=device)], signs)
        controls.append(
            [
                r.general(tail, base, after, reader, variants[:, i, 0], indices, device)
                for i in range(3)
            ]
        )
    if versions != [v._version for v in params]:
        raise ValueError("Reader changed")
    raw["control"] = np.asarray(controls)
    raw["replayError"] = np.concatenate((base_err, err, post))
    raw["testTokens"], raw["testLength"] = r.pad(lines)
    raw["secondsPerSlot"] = np.array(times)
    print("restored", raw["restoreError"].max(), flush=True)
    return raw


@torch.no_grad()
def run(name, path, root, out, device="cuda"):
    import rtm_repair_memowitnesshold_data as src

    start = perf_counter()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = src.MODELS.index(name)
    n = 8003 + j
    dest = out / src.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    d = src.io.load(root / src.DEST.name, src.PINS[8002])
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
            "sources": [src.PINS[k] for k in (8002, 7946 + j, 6899 + j)],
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
            "layout": "Same hidden state, residual and auxiliary. Slot, trust, 1024 rows, endpoint or fresh weight, path, answer. Step is split, other contains uniform, whole, reverse internal. Live tests at 256 fixed rows. Control by slot, weight, profile, display, prompt, measurement.",
            "paths": layer.PATHS,
            "variants": layer.VARIANTS,
            "weights": layer.WEIGHTS,
        },
        raw,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

"""R8105–8106. Use the archived adapters on new sentences with no updates."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memodriftpair_data as p
import torch
from rtm_repair_memotopic_run import encode, field, similarities
from rtm_repair_memotopicfresh_run import restore


def perturb(features, name):
    """Change current service receipts in memory, never in the text."""
    arm = {
        "swapSlot": "slot",
        "swapExternal": "external",
        "swapNoIndividuals": "noIndividuals",
        "restore": "slot",
    }.get(name, name)
    if name not in p.ARMS:
        raise ValueError("Unknown memory intervention")
    if name == arm:
        return arm, features
    z = features.clone()
    z[:, [5, 7]] = -z[:, [5, 7]]
    if name == "restore":
        z[:, [5, 7]] = -z[:, [5, 7]]
    return arm, z


@torch.no_grad()
def collect(net, tok, v, raw, device):
    start = perf_counter()
    np.testing.assert_array_equal(raw["keys"][:256], v["keys"][:256])
    scale = raw["scale"]
    if scale.shape != (6,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid scale")
    sim = similarities(net, tok, v, device)
    np.testing.assert_allclose(sim[:256], raw["sim"][:256], rtol=0, atol=1e-5)
    sim[:256] = raw["sim"][:256]
    test = {k: arr[256:] for k, arr in v.items()}
    data = encode(tok, test)
    diff = sim[256:, 0] - sim[256:, 1]
    keys = test["keys"].astype(np.float32)
    features = np.column_stack((2 * keys - 1, diff / scale)).astype(np.float32)
    entries = {**data, "features": features}
    e = {k: torch.as_tensor(a, device=device) for k, a in entries.items()}
    width = net.lm_head.weight.shape[1]
    mems = [restore(raw, width, name, device) for name in ("slot", "external")]
    layers = net.model.language_model.layers
    block = layers[len(layers) // 3]
    if int(raw["layer"]) != len(layers) // 3:
        raise ValueError("Unexpected layer")
    lane = torch.as_tensor(test["keys"][:, 3], dtype=torch.long, device=device)
    logits = np.empty((len(keys), len(p.ARMS), 8), np.float32)
    timing = [perf_counter() - start]
    for j, name in enumerate(p.ARMS):
        start = perf_counter()
        arm, changed = perturb(e["features"], name)
        m = mems[int(arm == "external")]
        view = {**e, "features": changed}
        for off in range(0, len(keys), 16):
            ix = torch.arange(off, min(off + 16, len(keys)), device=device)
            logits[off : off + len(ix), j] = (
                field(net, m, block, view, ix, arm, lane[ix]).cpu().numpy()
            )
        timing.append(perf_counter() - start)
        print("evaluated", name, flush=True)
    return {
        **data,
        "sim": sim,
        "keys": v["keys"],
        "scale": scale,
        "weights": np.stack([m.router.detach().cpu().numpy() for m in mems]),
        "seconds": np.array(timing),
        "logits": logits,
    }


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    j = p.MODELS.index(name)
    n = 8105 + j
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8104]))
    src = root / p.first.file(8087 + j, name).name
    raw = p.io.load(src, p.PINS[8087 + j])
    meta = json.loads(src.read_text())
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        net.training
        or any(t.requires_grad for t in net.parameters())
        or meta["name"] != name
        or meta["revision"] != rev
    ):
        raise ValueError("Unexpected backbone")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    x = collect(net, tok, v, raw, device)
    if [t._version for t in net.parameters()] != versions or not all(
        np.isfinite(a).all() for a in x.values()
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8104], p.PINS[8087 + j]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "One quantity forward per arm and display. Reverse current receipt bits only in memory, retaining every token of the original prompt. Restore all adapter parameters from the original fitted reader. No training or southern label access.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

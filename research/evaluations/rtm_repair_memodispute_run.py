"""R8192–93. Predict both possible replies using the frozen R8183–84 adapters."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memodispute_data as p
import torch
from rtm_repair_memodispute_features import beliefs
from rtm_repair_memofollow_run import (
    Follow,
    encode,
    extract,
    fingerprint,
    general,
    score,
)


def load_model(width, prior, arm, device):
    m = Follow(width, amount_only=arm == "amount")
    m.load_state_dict(
        {k: torch.from_numpy(prior[arm + "_" + k]) for k in m.state_dict()}
    )
    return m.eval().requires_grad_(False).to(device)


@torch.no_grad()
def predict(net, block, models, e, slots):
    # slots[:,0:4] are prior, response zero, response one, nearest.
    calls = []
    outputs = {}

    def invoke(label, arm, index):
        e["x"][:, 5:].copy_(slots[:, index])
        start = perf_counter()
        m = models.get(arm, models["slot"])
        logits = [
            score(net, block, m, e, ix, arm)
            for ix in torch.arange(len(slots), device=slots.device).split(16)
        ]
        outputs[label] = torch.cat(logits).cpu().numpy()
        calls.append(perf_counter() - start)
        print("evaluated", label, flush=True)

    for name, index in (("prior", 0), ("nearest", 3), ("off", 0)):
        invoke(name, "off" if name == "off" else "slot", index)
    for arm in p.ARMS[:5]:
        for bit in range(2):
            invoke(arm + str(bit), arm, 1 + bit)
    # Force the opposite evidence immediately before each restoration.
    for bit in range(2):
        e["x"][:, 5:].copy_(slots[:, 2 - bit])
        invoke("restore" + str(bit), "slot", 1 + bit)
        if not torch.equal(e["x"][:, 5:], slots[:, 1 + bit]):
            raise ValueError("Failed to restore features")
    logits = np.stack(
        [
            np.stack(
                [outputs[a + str(bit) if a not in outputs else a] for a in p.ARMS],
                axis=1,
            )
            for bit in (0, 1)
        ],
        axis=1,
    )
    return {
        "logits": logits,
        "timing": np.array(calls),
        "paths": np.array(list(outputs)),
    }


def collect(net, tok, v, device, prior):
    start = perf_counter()
    before = general(net, tok, v["general"], device)
    emb = np.concatenate(
        [
            extract(net, tok, v["conditions"][part], device)
            for part in (slice(128), slice(128, None))
        ]
    ).reshape(256, -1)
    np.testing.assert_allclose(emb[:128], prior["emb"][:128], atol=1e-5, rtol=0)
    x = beliefs(emb, v["bits"], v["train"])
    layers = net.model.language_model.layers
    i = len(layers) // 3
    np.testing.assert_equal(int(prior["layer"]), i)
    width = net.lm_head.weight.shape[-1]
    models = {name: load_model(width, prior, name, device) for name in p.ARMS[:3]}
    inp = encode(tok, v, slice(128, None))
    np.testing.assert_array_equal(inp["ids"], prior["ids"])
    e = {k: torch.as_tensor(t, device=device) for k, t in inp.items()}
    raw = (2 * v["bits"][128:].astype(np.int64) - 1).reshape(-1, 5)
    e["x"] = torch.zeros((1024, 9), device=device)
    e["x"][:, :5] = torch.as_tensor(raw, device=device)
    features = np.concatenate((x["coeff"], x["nearest"][:, None]), axis=1)
    slots = torch.as_tensor(
        features, dtype=torch.float32, device=device
    ).repeat_interleave(8, dim=0)
    prep = perf_counter() - start
    result = predict(net, layers[i], models, e, slots)
    np.testing.assert_array_equal(e["x"][:, :5].cpu().numpy(), raw)
    if not np.array_equal(
        slots.cpu().numpy(), np.repeat(features.astype(np.float32), 8, axis=0)
    ):
        raise ValueError("Evidence mutated")
    diff = abs(before - general(net, tok, v["general"], device)).max(-1)
    return dict(
        **x,
        **inp,
        **result,
        generalMax=diff,
        emb=emb,
        layer=np.asarray(i),
        prep=np.asarray(prep),
        fingerprints=np.stack([fingerprint(m) for m in models.values()]),
    )


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    n = 8192 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.io.load(root / p.DEST.name, p.PINS[8191])
    prev = n - 9
    src = root / p.old.file(prev, name).name
    prior = p.io.load(src, p.PINS[prev])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        json.loads(src.read_text())["revision"] != rev
        or net.training
        or any(t.requires_grad for t in net.parameters())
    ):
        raise ValueError("Expected frozen backbone")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    x = collect(net, tok, v, device, prior)
    if [t._version for t in net.parameters()] != versions or not all(
        np.isfinite(a).all() for a in x.values() if a.dtype.kind in "iuf"
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8191], p.PINS[prev]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Same three frozen adapters. Each method commits both possible responses to one request-specific intervention before seeing its answer. Times follow paths in raw data.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

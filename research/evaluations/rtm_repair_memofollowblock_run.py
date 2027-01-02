"""R8183–84. Cross frozen and retrained adapters with ridge and nearest evidence."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memofollowblock_data as p
import torch
from rtm_repair_memofollow_features import coefficients as original
from rtm_repair_memofollow_run import (
    Follow,
    encode,
    evaluate,
    extract,
    fingerprint,
    fit,
    general,
    score,
)
from rtm_repair_memofollowblock_features import coefficients


def prior_model(w, raw, device):
    m = Follow(w)
    m.load_state_dict({k: torch.from_numpy(raw["slot_" + k]) for k in m.state_dict()})
    return m.eval().requires_grad_(False).to(device)


@torch.no_grad()
def cross(net, block, old, new, e, ridge):
    alternate = e["x"].clone()
    alternate[:, 5:] = torch.as_tensor(
        ridge, device=alternate.device, dtype=alternate.dtype
    ).repeat_interleave(8, 0)
    outputs = []
    times = []
    for model, features in ((old, alternate), (old, e["x"]), (new, alternate)):
        start = perf_counter()
        view = {**e, "x": features}
        rows = torch.arange(len(features), device=features.device)
        values = [score(net, block, model, view, ix, "slot") for ix in rows.split(16)]
        outputs.append(torch.cat(values).cpu().numpy())
        times.append(perf_counter() - start)
        print("evaluated", p.ARMS[7 + len(outputs)], flush=True)
    return np.stack(outputs, 1), np.asarray(times)


def collect(net, tok, v, device, prior):
    start = perf_counter()
    before = general(net, tok, v["general"], device)
    # Pool only valid tokens, with separate batches and padding for each split.
    emb = np.concatenate(
        [
            extract(net, tok, v["conditions"][part], device)
            for part in (slice(128), slice(128, None))
        ]
    ).reshape(256, -1)
    coeff, nearest = coefficients(emb, v["bits"], v["train"], v["trainGroup"])
    ridge = original(emb, v["bits"], v["train"])
    np.testing.assert_allclose(emb[:128], prior["emb"][:128], atol=1e-5, rtol=0)
    x = np.concatenate(
        (2 * v["bits"] - 1, np.broadcast_to(coeff[:, None], (256, 8, 4))), axis=-1
    ).astype(np.float32)

    def tensors(part):
        a = encode(tok, v, part)
        return {
            k: torch.as_tensor(s, device=device)
            for k, s in dict(**a, x=x[part].reshape(-1, 9)).items()
        }

    tr, te = tensors(slice(128)), tensors(slice(128, None))
    steps = torch.as_tensor(v["steps"], device=device)
    y = torch.as_tensor(v["train"].reshape(-1), device=device, dtype=torch.long)
    layers = net.model.language_model.layers
    i = len(layers) // 3
    width = net.lm_head.weight.shape[-1]
    block = layers[i]
    mems = {}
    raw = {}
    prep = perf_counter() - start
    hashes = []
    traces = []
    timing = []
    print("inputs", tr["tokens"].shape, te["tokens"].shape, flush=True)
    for arm in p.ARMS[:3]:
        torch.manual_seed(p.SEED + 2)
        m = Follow(width, amount_only=arm == "amount")
        hashes.append(fingerprint(m))
        m.to(device)
        start = perf_counter()
        traces.append(fit(net, block, m, tr, y, steps, arm))
        timing.append(perf_counter() - start)
        mems[arm] = m.eval().requires_grad_(False)
        raw.update(
            {arm + "_" + k: t.detach().cpu().numpy() for k, t in m.state_dict().items()}
        )
    if not all(np.array_equal(hashes[0], h) for h in hashes):
        raise ValueError("Unmatched initialization")
    np.testing.assert_array_equal(np.stack(hashes), prior["initial"])
    np.testing.assert_array_equal(tr["tokens"].cpu().numpy(), prior["trainTokens"])
    logits, times = evaluate(net, block, mems, te)
    more, extra = cross(
        net, block, prior_model(width, prior, device), mems["slot"], te, ridge[128:]
    )
    logits = np.concatenate((logits, more), 1)
    times = np.concatenate((times, extra))
    np.testing.assert_array_equal(te["x"].cpu().numpy(), x[128:].reshape(-1, 9))
    diff = abs(before - general(net, tok, v["general"], device)).max(-1)
    return dict(
        **raw,
        nearest=nearest,
        ridge=ridge,
        emb=emb,
        coeff=coeff,
        bits=v["bits"],
        x=x,
        initial=np.stack(hashes),
        trace=np.stack(traces),
        prepSeconds=np.asarray(prep),
        trainSeconds=np.array(timing),
        testSeconds=times,
        logits=logits.reshape(128, 8, len(p.ARMS), 2),
        generalMax=diff,
        layer=np.asarray(i),
        trainTokens=tr["tokens"].cpu().numpy(),
        testTokens=te["tokens"].cpu().numpy(),
        positions=te["positions"].cpu().numpy(),
        ids=te["ids"].cpu().numpy(),
    )


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    n = 8183 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8182]))
    prev = n - 15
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
        np.isfinite(a).all() for a in x.values()
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8182], p.PINS[prev]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Full, amount-only and external fits start from the same weights. Exclude all members of the same family when transferring the nearest training profile. Last three paths cross old and new weights and evidence. The latest main approval is flipped only in memory, then restored in place.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

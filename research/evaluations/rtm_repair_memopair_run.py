"""R8273–74. Matched pairs with partial damage and a separate reversal replication."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memopair_data as p
import torch
from rtm_repair_memodiscount_layer import Discount
from rtm_repair_memodiscount_run import GeneralLog
from rtm_repair_memodiscount_stale import altered
from rtm_repair_memopair_support import infer, simulate, table
from rtm_repair_memoplaceone_run import forward, general_active
from rtm_repair_memosplit_run import (
    encode,
    evidence,
    extract,
    fingerprint,
    general,
    inputs,
)


@torch.no_grad()
def evaluate(net, block, mems, t, changed, partial):
    x = t["x"].clone()
    result = np.empty((len(x), 2, len(p.ARMS), 2), np.float32)
    scores = np.zeros((len(x), 2, len(p.ARMS), 8), np.float32)
    paths, timing = [], []
    baseline = None

    def run(name, reply):
        nonlocal baseline
        m = mems.get(name, mems["slot"])
        k = p.ARMS.index(name)
        start = perf_counter()
        values, selection, queries = [], [], []
        for z, seq in zip(x.split(16), t["tokens"].split(16), strict=True):
            if name == "off":
                raw = net(input_ids=seq, use_cache=False, logits_to_keep=1).logits[
                    :, -1
                ]
                values.append(raw.index_select(1, t["ids"]).float())
            else:
                values.append(
                    forward(
                        net,
                        block,
                        m,
                        name,
                        z,
                        seq,
                        t["ids"],
                        lambda q: queries.append(q.clone()),
                    )
                )
                selection.append(m.scores)
        result[:, reply, k] = torch.cat(values).cpu().numpy()
        if name != "off":
            scores[:, reply, k] = torch.cat(selection).cpu().numpy()
            query = torch.cat(queries)
            if baseline is None:
                baseline = query
            elif not torch.equal(query, baseline):
                raise ValueError("Different pre-edit query")
        timing.append(perf_counter() - start)
        paths.append(name + str(reply))
        print("evaluated", paths[-1], timing[-1], flush=True)

    # The history branch has no current reply. Its sole observation is applied
    # when constructing the two conditional peak vectors.
    peaks = torch.as_tensor(
        partial["peaks"], device=x.device, dtype=x.dtype
    ).repeat_interleave(8, 0)
    x[:, 13:17] = torch.tensor(
        (2 * table()[1::2, partial["choice"]].T - 1).repeat(8, 0), device=x.device
    )
    for reply in (0, 1):
        x[:, -1] = 2 * reply - 1
        for name in p.ARMS[:7]:
            x[:, 5:13] = peaks[:, {"plain": 1, "drop": 2}.get(name, 0)]
            run(name, reply)
        x[:, -1] = 0
        x[:, 5:13] = peaks[:, 3 + reply]
        run("past", reply)

    def single(name):
        run(name, 0)
        k = p.ARMS.index(name)
        result[:, 1, k] = result[:, 0, k]
        scores[:, 1, k] = scores[:, 0, k]

    x[:, 5:13] = peaks[:, 0]
    single("skip")
    single("off")
    # Replace the prior, then restore it and reverse the response twice.
    x[:, 5:13] = peaks[:, 2]
    x[:, -1] = 1
    for reply in (0, 1):
        x[:, 5:13] = peaks[:, 0]
        x[:, -1].neg_()
        run("restore", reply)
    # Separate preregistered replication with the original 128-case bank.
    x.copy_(t["x"])
    for name in ("clean", "flipped"):
        if name == "flipped":
            x[:, 5:13] = changed
        for reply in (0, 1):
            x[:, -1] = 2 * reply - 1
            run(name, reply)
        x[:, -1] = 0
        single(name + "Skip")
    return {
        "logits": result,
        "scores": scores,
        "timing": np.asarray(timing),
        "paths": np.asarray(paths),
        "testQuery": baseline.float().cpu().numpy(),
    }


@torch.no_grad()
def collect(net, tok, v, device, prior):
    before = general(net, tok, v["general"], device)
    emb = np.concatenate(
        [
            extract(net, tok, v["conditions"][part], device)
            for part in (slice(128), slice(128, None))
        ]
    ).reshape(256, -1)
    args = emb, v["bits"], v["train"]
    e = evidence(*args, v["trainGroup"])
    x, keep = inputs(v, e)
    index, peak = altered(*args)
    eq = np.testing.assert_array_equal
    eq(keep, prior["keep"])
    eq(x[:128], prior["x"][:128])
    eq(encode(tok, v, slice(128))["tokens"], prior["trainTokens"])
    fields = encode(tok, v, slice(128, None))
    eq(fields["ids"], prior["ids"])
    te = {k: torch.as_tensor(value, device=device) for k, value in fields.items()}
    te["x"] = torch.as_tensor(x[128:].reshape(1024, 18), device=device)
    changed = torch.tensor(
        peak.reshape(128, 8).repeat(8, axis=0), device=device, dtype=torch.float32
    )
    layers = net.model.language_model.layers
    i = len(layers) // 3
    eq(i, prior["layer"])
    block = layers[i]
    memories, hashes = {}, []
    for arm in ("slot", "external"):
        m = Discount(net.lm_head.weight.shape[-1])
        m.load_state_dict(
            {k: torch.from_numpy(prior[arm + "_" + k]) for k in m.state_dict()}
        )
        hashes.append(fingerprint(m))
        memories[arm] = m.eval().requires_grad_(False).to(device)
    print("inputs", te["tokens"].shape, flush=True)
    archive = extract(net, tok, v["archive"], device).reshape(80, -1)
    sim, observed = simulate(archive, emb[128:], v["archiveTruth"], v["damage"])
    partial = infer(sim, observed)
    out = evaluate(net, block, memories, te, changed, partial)
    active = general_active(
        net,
        tok,
        block,
        memories["slot"],
        v["general"],
        torch.as_tensor(x[:120, 0], device=device),
        device,
        GeneralLog(),
    )
    diff = abs(before - general(net, tok, v["general"], device)).max(-1)
    eq(np.stack(hashes), np.stack([fingerprint(m) for m in memories.values()]))
    return dict(
        **e,
        **out,
        archive=archive,
        sim=sim,
        observed=observed,
        **{"partial" + k: v for k, v in partial.items()},
        **active,
        **fields,
        emb=emb,
        x=x,
        keep=keep,
        staleIndex=index,
        stalePeak=peak,
        fingerprints=np.stack(hashes),
        generalMax=diff,
        layer=np.asarray(i),
    )


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    n = 8273 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.io.load(root / p.DEST.name, p.PINS[8272])
    src = root / p.last.previous.file(n - 33, name).name
    prior = p.io.load(src, p.PINS[n - 33])
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if (
        json.loads(src.read_text())["revision"] != rev
        or net.training
        or any(t.requires_grad for t in net.parameters())
    ):
        raise ValueError("Expected same frozen backbone")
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
            "sources": [p.PINS[8272], p.PINS[n - 33]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Current or historical replies, two-bit damage and separate full-inversion comparison. Same pre-edit query and frozen weights. No training.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

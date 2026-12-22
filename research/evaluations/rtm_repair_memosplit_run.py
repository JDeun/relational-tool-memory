"""R8216–17. Same attention reader at an internal block and at the final readout."""

import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memosplit_data as p
import torch
from rtm_repair_memofollow_run import encode, extract, fingerprint, general
from rtm_repair_memosplit_features import evidence
from rtm_repair_memosplit_layer import Split, place
from torch.nn import functional as F


def inputs(v, e):
    feature = np.column_stack(
        (e["peak"].reshape(256, 8), e["probe"], np.r_[e["reply"], np.zeros(128)])
    )
    x = np.concatenate(
        (2 * v["bits"] - 1, np.broadcast_to(feature[:, None], (256, 8, 13))), -1
    )
    a, b, c, d, q = v["bits"][:128].transpose(2, 0, 1)
    keep = (4 * q + 2 * (a ^ b) + (c ^ d)) != e["choice"][:128, None]
    if not (keep.sum(1) == 7).all():
        raise ValueError("Must exclude the observed state")
    return x.astype(np.float32), keep


def forward(net, block, m, arm, x, tokens, ids):
    layer = net.lm_head if arm == "external" else block
    edit = nullcontext() if arm == "off" else place(layer, m, x, arm)
    with edit:
        out = net(input_ids=tokens, use_cache=False, logits_to_keep=1)
        logits = out.logits[:, -1]
        return (
            logits.index_select(1, ids).float() if ids is not None else logits.float()
        )


def fit(net, block, m, arm, tr, y, steps):
    opt = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=0)
    trace = []
    for i, ix in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        logit = forward(net, block, m, arm, tr["x"][ix], tr["tokens"][ix], tr["ids"])
        loss = F.cross_entropy(logit, y[ix], ignore_index=-100)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append([loss.item(), norm.item(), m.sharp.item(), m.trust.item()])
        if (i + 1) % 32 == 0:
            print(arm, i + 1, trace[-1], flush=True)
    return np.asarray(trace)


@torch.no_grad()
def evaluate(net, block, mems, t):
    # Same array is changed to the opposite reply and then changed back again.
    x = t["x"].clone()
    result = np.empty((len(x), 2, 9, 2), np.float32)
    paths = []
    timing = []

    def run(name, reply):
        m = mems.get(name, mems["slot"])
        start = perf_counter()
        y = (
            torch.cat(
                [
                    forward(net, block, m, name, z, seq, t["ids"])
                    for z, seq in zip(x.split(16), t["tokens"].split(16), strict=True)
                ]
            )
            .cpu()
            .numpy()
        )
        timing.append(perf_counter() - start)
        paths.append(name + str(reply))
        result[:, reply, p.ARMS.index(name)] = y
        print("evaluated", paths[-1], timing[-1], flush=True)

    for reply in (0, 1):
        x[:, -1] = 2 * reply - 1
        for name in p.ARMS[:5] + ("noHistory",):
            run(name, reply)
    # +/- -> -/+ operations happen in place. Recover the two original branches.
    for reply in (0, 1):
        x[:, -1].neg_()
        if not (x[:, -1] == 2 * reply - 1).all():
            raise ValueError("Bad response reversal")
        run("restore", reply)
    x[:, -1] = 0
    if not torch.equal(t["x"], x):
        raise ValueError("Modified observations")
    for arm in ("noCheck", "off"):
        run(arm, 0)
        k = p.ARMS.index(arm)
        result[:, 1, k] = result[:, 0, k]
    return {"logits": result, "timing": np.array(timing), "paths": np.array(paths)}


@torch.no_grad()
def general_active(net, tok, block, m, questions, remembered, device):
    # Cycle through unrelated training records with the write enabled.
    # Length buckets and sequence order match the disabled check.
    by_length = {}
    for i, q in enumerate(questions):
        ids = tok(str(q), add_special_tokens=True).input_ids
        if len(ids) < 5:
            raise ValueError("Need at least five tokens")
        by_length.setdefault(len(ids), []).append((i, ids))
    top = np.empty((len(questions), 2), np.int64)
    kl = np.empty(len(questions), np.float64)
    for batch in by_length.values():
        for offset in range(0, len(batch), 8):
            idx, seq = zip(*batch[offset : offset + 8], strict=True)
            rows = list(idx)
            x = remembered[rows]
            tokens = torch.tensor(seq, device=device)
            a, b = [
                forward(net, block, m, arm, x, tokens, None).double().log_softmax(-1)
                for arm in ("off", "slot")
            ]
            top[rows] = torch.stack((a.argmax(-1), b.argmax(-1)), 1).cpu().numpy()
            kl[rows] = (a.exp() * (a - b)).sum(-1).cpu().numpy()
    if kl.min() < -1e-10:
        raise ValueError("Negative KL")
    return {"top": top, "kl": kl.clip(min=0)}


def collect(net, tok, v, device):
    start = perf_counter()
    before = general(net, tok, v["general"], device)
    emb = np.concatenate(
        [
            extract(net, tok, v["conditions"][part], device)
            for part in (slice(128), slice(128, None))
        ]
    ).reshape(256, -1)
    e = evidence(emb, v["bits"], v["train"], v["trainGroup"])
    x, keep = inputs(v, e)

    def tensors(part):
        fields = encode(tok, v, part)
        fields["x"] = x[part].reshape(-1, 18)
        return {k: torch.as_tensor(a, device=device) for k, a in fields.items()}

    tr, te = tensors(slice(128)), tensors(slice(128, None))
    labels = np.where(keep, v["train"], -100).reshape(-1)
    if not keep.reshape(-1)[v["steps"]].any(1).all():
        raise ValueError("All-masked batch")
    y = torch.as_tensor(labels, device=device, dtype=torch.long)
    steps = torch.as_tensor(v["steps"], device=device)
    layers = net.model.language_model.layers
    i = len(layers) // 3
    width = net.lm_head.weight.shape[-1]
    block = layers[i]
    mems, raw = {}, {}
    prep = perf_counter() - start
    hashes, traces, timing = [], [], []
    print("inputs", tr["tokens"].shape, te["tokens"].shape, flush=True)
    for arm in p.ARMS[:3]:
        torch.manual_seed(p.SEED + 2)
        m = Split(width)
        hashes.append(fingerprint(m))
        m.to(device)
        start = perf_counter()
        traces.append(fit(net, block, m, arm, tr, y, steps))
        timing.append(perf_counter() - start)
        mems[arm] = m.eval().requires_grad_(False)
        raw.update(
            {arm + "_" + k: t.detach().cpu().numpy() for k, t in m.state_dict().items()}
        )
    if not all(np.array_equal(hashes[0], a) for a in hashes):
        raise ValueError("Unmatched initialization")
    out = evaluate(net, block, mems, te)
    active = general_active(
        net, tok, block, mems["slot"], v["general"], tr["x"][::8], device
    )
    diff = abs(before - general(net, tok, v["general"], device)).max(-1)
    return dict(
        **raw,
        **e,
        **out,
        **active,
        emb=emb,
        x=x,
        keep=keep,
        initial=np.stack(hashes),
        trace=np.stack(traces),
        prepSeconds=np.asarray(prep),
        trainSeconds=np.array(timing),
        generalMax=diff,
        layer=np.asarray(i),
        trainTokens=tr["tokens"].cpu().numpy(),
        tokens=te["tokens"].cpu().numpy(),
        positions=te["positions"].cpu().numpy(),
        ids=te["ids"].cpu().numpy(),
    )


def run(name, path, root, out, device="cuda"):
    import rtm_failure_log_read as checkpoint

    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    n = 8216 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8215]))
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if net.training or any(t.requires_grad for t in net.parameters()):
        raise ValueError("Expected frozen backbone")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    x = collect(net, tok, v, device)
    if [t._version for t in net.parameters()] != versions or not all(
        np.isfinite(a).all() for a in x.values() if a.dtype.kind in "iuf"
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8215]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Three matched fits with one diagnostic masked from the training loss. Test every response before grading. Force unrelated writes on general prompts and compare disabled logits.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

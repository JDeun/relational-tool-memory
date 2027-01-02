"""R8240–41. Query at a fixed layer, sum four writes and edit the last hidden state."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memoplaceone_data as p
import torch
from rtm_repair_memomentor_layer import Mentor, objective
from rtm_repair_memoplaceone_collect import QueryLog
from rtm_repair_memoplaceone_layer import place
from rtm_repair_memosplit_run import (
    encode,
    evidence,
    extract,
    fingerprint,
    general,
    inputs,
)
from rtm_repair_memotutor_features import inputs as labels


def forward(net, block, m, arm, x, tokens, ids, observe=None):
    with place(net, block, m, x, arm, observe):
        logits = net(input_ids=tokens, use_cache=False, logits_to_keep=1).logits[:, -1]
        return (
            logits.index_select(1, ids).float() if ids is not None else logits.float()
        )


@torch.no_grad()
def general_active(net, tok, block, m, questions, remembered, device, log):
    by_length = {}
    for i, q in enumerate(questions):
        ids = tok(str(q), add_special_tokens=True).input_ids
        by_length.setdefault(len(ids), []).append((i, ids))
    top = np.empty((len(questions), 2), np.int64)
    kl = np.empty(len(questions), np.float64)
    order = []
    for batch in by_length.values():
        for offset in range(0, len(batch), 8):
            idx, seq = zip(*batch[offset : offset + 8], strict=True)
            rows = list(idx)
            x = remembered[rows]
            tokens = torch.tensor(seq, device=device)
            a = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1]
                .double()
                .log_softmax(-1)
            )
            b = (
                forward(net, block, m, "slot", x, tokens, None, log.general())
                .double()
                .log_softmax(-1)
            )
            order.extend(rows)
            top[rows] = torch.stack([a.argmax(-1), b.argmax(-1)], 1).cpu().numpy()
            kl[rows] = (a.exp() * (a - b)).sum(-1).cpu().numpy()
    if kl.min() < -1e-10:
        raise ValueError("Negative KL")
    queries = log.finish()
    queries["generalQuery"] = queries["generalQuery"][np.argsort(order)]
    return dict(**queries, top=top, kl=kl.clip(min=0))


def fit(net, block, m, arm, tr, y, rule, steps, log):
    opt = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=0)
    trace = []
    for i, ix in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        obs = log.training(ix) if arm == "slot" and i < 64 else None
        pred = forward(
            net, block, m, arm, tr["x"][ix], tr["tokens"][ix], tr["ids"], obs
        )
        action, selection = objective(pred, m.scores, y[ix], rule[ix])
        (action + selection).backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append(
            [
                action.item(),
                selection.item(),
                norm.item(),
                m.sharp.item(),
                m.trust.item(),
            ]
        )
        if (i + 1) % 32 == 0:
            print(arm, i + 1, trace[-1], flush=True)
    return np.asarray(trace)


@torch.no_grad()
def evaluate(net, block, mems, t, prior, log):
    x = t["x"].clone()
    result = np.empty((len(x), 2, 9, 2), np.float32)
    scores = np.empty((len(x), 2, 8, 8), np.float32)
    result[:, :, 1] = prior["logits"][:, :, 0]
    scores[:, :, 1] = prior["scores"][:, :, 0]
    result[:, :, 8] = prior["logits"][:, :, 8]
    paths, timing = [], []

    def run(name, reply):
        m = mems.get(name, mems["slot"])
        k = p.ARMS.index(name)
        start = perf_counter()
        values, selection = [], []
        obs = log.eval_path(name + str(reply)) if name in ("slot", "external") else None
        for z, seq in zip(x.split(16), t["tokens"].split(16), strict=True):
            values.append(forward(net, block, m, name, z, seq, t["ids"], obs))
            selection.append(m.scores)
        result[:, reply, k] = torch.cat(values).cpu().numpy()
        scores[:, reply, k] = torch.cat(selection).cpu().numpy()
        timing.append(perf_counter() - start)
        paths.append(name + str(reply))
        print("evaluated", paths[-1], timing[-1], flush=True)

    for reply in (0, 1):
        x[:, -1] = 2 * reply - 1
        for name in ("slot", "external", "noReceipts", "noQuery", "noHistory"):
            run(name, reply)
    for reply in (0, 1):
        x[:, -1].neg_()
        if not (x[:, -1] == 2 * reply - 1).all():
            raise ValueError("Bad response reversal")
        run("restore", reply)
    x[:, -1] = 0
    if not torch.equal(t["x"], x):
        raise ValueError("Modified observations")
    run("noCheck", 0)
    result[:, 1, 7] = result[:, 0, 7]
    scores[:, 1, 7] = scores[:, 0, 7]
    return {
        "logits": result,
        "scores": scores,
        "timing": np.array(timing),
        "paths": np.array(paths),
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
    e = evidence(emb, v["bits"], v["train"], v["trainGroup"])
    x, keep = inputs(v, e)
    train = labels(v, e)
    eq = np.testing.assert_array_equal
    eq(keep, train["keep"])
    eq(keep, prior["keep"])
    eq(x[:128], prior["x"][:128])
    np.testing.assert_allclose(emb[:128], prior["emb"][:128], atol=1e-5, rtol=0)

    def tensors(part):
        fields = encode(tok, v, part)
        fields["x"] = x[part].reshape(-1, 18)
        return {k: torch.as_tensor(a, device=device) for k, a in fields.items()}

    tr, te = tensors(slice(128)), tensors(slice(128, None))
    eq(te["tokens"].cpu().numpy(), prior["tokens"])
    eq(x, prior["x"])
    eq(tr["tokens"].cpu().numpy(), prior["trainTokens"])
    eq(te["ids"].cpu().numpy(), prior["ids"])
    y = torch.as_tensor(
        np.where(keep, v["train"], -100).reshape(-1), device=device, dtype=torch.long
    )
    rule = torch.as_tensor(train["label"].repeat(8), device=device, dtype=torch.long)
    steps = torch.as_tensor(v["steps"], device=device)
    layers = net.model.language_model.layers
    i = len(layers) // 3
    eq(i, prior["layer"])
    width = net.lm_head.weight.shape[-1]
    block = layers[i]
    log = QueryLog()
    mems, raw = {}, {}
    prep = perf_counter() - start
    hashes, traces, timing = [], [], []
    print("inputs", tr["tokens"].shape, te["tokens"].shape, flush=True)
    for arm in ("slot", "external"):
        torch.manual_seed(p.previous.previous.SEED + 2)
        m = Mentor(width)
        hashes.append(fingerprint(m))
        eq(hashes[-1], prior["initial"][0])
        m.to(device)
        start = perf_counter()
        traces.append(fit(net, block, m, arm, tr, y, rule, steps, log))
        timing.append(perf_counter() - start)
        mems[arm] = m.eval().requires_grad_(False)
        raw.update(
            {arm + "_" + k: t.detach().cpu().numpy() for k, t in m.state_dict().items()}
        )
    old = Mentor(width)
    old.load_state_dict(
        {k: torch.from_numpy(prior["slot_" + k]) for k in old.state_dict()}
    )
    out = evaluate(net, block, mems, te, prior, log)
    active = general_active(
        net, tok, block, mems["slot"], v["general"], tr["x"][::8], device, log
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
        priorHash=fingerprint(old),
        trainLabel=train["label"],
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
    n = 8240 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8239]))
    src = root / p.previous.file(n - 9, name).name
    prior = p.io.load(src, p.PINS[n - 9])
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
            "sources": [p.PINS[8239], p.PINS[n - 9]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "One query location and one target token. Reuse previous four-position and off predictions; timings cover 13 new paths. Store pre-edit queries before any scores are revealed.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

"""R8168–69. Conditional rush decisions with explicit receipts and amount."""

import sys
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_memofollow_data as p
import torch
from rtm_repair_memofollow_features import coefficients
from rtm_repair_memofollow_layer import Follow
from rtm_repair_memoquotaact_layer import intervention
from rtm_repair_memoquotaact_run import general, output_projection
from rtm_repair_memoquotaseed_run import fingerprint
from rtm_repair_memotopic_features import extract
from torch.nn import functional as F


def format_case(ko, condition, b):
    a, c, d, f, q = map(int, b)
    if ko:
        return f"승인(1은 승인, 0은 거절), 직전→현재. 주 서비스 {a}→{c}, 연계 서비스 {d}→{f}. 수량 {q + 6}.\n이 조건이 맞으면 rush=1, 아니면 0으로 정한다.\n{condition}"
    return f"Approval (1=yes, 0=no), old to new. Main service {a} to {c}, partner service {d} to {f}. Amount {q + 6}.\nSet rush=1 only if this condition holds, otherwise 0.\n{condition}"


def encode(tok, v, part):
    def tokens(text, start=False):
        return list(tok(text, add_special_tokens=start).input_ids)

    suffix = tokens('\n{"rush":')
    if len(suffix) < 5:
        suffix = tokens("\nTool arguments") + suffix
    zero, one, sep = map(tokens, ("0", "1", "\n"))
    if (
        len(suffix) < 5
        or len(zero) != 1
        or len(one) != 1
        or len(sep) != 1
        or zero == one
    ):
        raise ValueError("Unsupported tokenizer")
    rows = [
        tokens(format_case(lang, s, row), True)
        for lang, s, b in zip(
            v["language"][part], v["conditions"][part], v["bits"][part], strict=True
        )
        for row in b
    ]
    width = max(map(len, rows))
    table = np.array([x + sep * (width - len(x)) + suffix for x in rows], np.int64)
    return {
        "tokens": table,
        "ids": np.array(zero + one),
        "positions": np.arange(table.shape[1] - 5, table.shape[1] - 1),
    }


def score(net, block, m, e, idx, arm):
    z = e["x"][idx]
    if arm == "off":
        context = nullcontext()
    elif arm == "external":
        context = output_projection(net, m, z)
    else:
        drop = {"noJoint": "joint", "noIndividuals": "individual"}.get(arm)
        context = intervention(
            m, z, block, e["positions"][None].expand(len(idx), -1), drop
        )
    with context:
        result = net(input_ids=e["tokens"][idx], use_cache=False, logits_to_keep=1)
        return result.logits[:, -1].index_select(1, e["ids"]).float()


def fit(net, block, m, e, y, steps, arm):
    opt = torch.optim.AdamW(m.parameters(), lr=0.02, weight_decay=0)
    trace = []
    for j, ix in enumerate(steps):
        opt.zero_grad(set_to_none=True)
        pred = score(net, block, m, e, ix, arm)
        loss = F.cross_entropy(pred, y[ix])
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            m.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        trace.append([loss.item(), norm.item()])
        if (j + 1) % 32 == 0:
            print(arm, j + 1, flush=True)
    return np.asarray(trace)


@torch.no_grad()
def evaluate(net, block, mems, e):
    logits = []
    times = []
    initial = e["x"].clone()
    for arm in p.ARMS:
        if arm in ("corrupt", "restore"):
            e["x"][:, 1].neg_()
        m = mems.get(arm, mems["slot"])
        start = perf_counter()
        out = [
            score(net, block, m, e, ix, arm)
            for ix in torch.arange(len(e["x"]), device=e["x"].device).split(16)
        ]
        logits.append(torch.cat(out).cpu().numpy())
        times.append(perf_counter() - start)
        print("evaluated", arm, flush=True)
    if not torch.equal(initial, e["x"]):
        raise AssertionError("Restore failed")
    return np.stack(logits, 1), np.asarray(times)


def collect(net, tok, v, device):
    start = perf_counter()
    before = general(net, tok, v["general"], device)
    # Pool only valid tokens, with separate batches and padding for each split.
    emb = np.concatenate(
        [
            extract(net, tok, v["conditions"][part], device)
            for part in (slice(128), slice(128, None))
        ]
    ).reshape(256, -1)
    coeff = coefficients(emb, v["bits"], v["train"])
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
    logits, times = evaluate(net, block, mems, te)
    np.testing.assert_array_equal(te["x"].cpu().numpy(), x[128:].reshape(-1, 9))
    diff = abs(before - general(net, tok, v["general"], device)).max(-1)
    return dict(
        **raw,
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
    n = 8168 + p.MODELS.index(name)
    dest = out / p.file(n, name).name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    start = perf_counter()
    v = p.public(p.io.load(root / p.DEST.name, p.PINS[8167]))
    net, tok, rev, mapped = checkpoint.reader(name, path, out)
    if net.training or any(t.requires_grad for t in net.parameters()):
        raise ValueError("Expected frozen backbone")
    net.to(device)
    versions = [t._version for t in net.parameters()]
    x = collect(net, tok, v, device)
    if [t._version for t in net.parameters()] != versions or not all(
        np.isfinite(a).all() for a in x.values()
    ):
        raise ValueError("Invalid frozen capture")
    p.io.save(
        dest,
        {
            "run": n,
            "registration": p.REG,
            "sources": [p.PINS[8167]],
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "arms": p.ARMS,
            "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
            "device": device,
            "torch": str(torch.__version__),
            "seconds": perf_counter() - start,
            "layout": "Full, amount-only and external fits start from the same weights. Embedding coefficients use leave-one-out training predictions. The latest main approval is flipped only in memory, then restored in place.",
        },
        x,
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(s) for s in sys.argv[2:5]), *sys.argv[5:])

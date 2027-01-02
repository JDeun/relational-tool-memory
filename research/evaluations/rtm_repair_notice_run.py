"""R6255/56. Select a diagnostic intervention via two writes to the last MLP."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as adapter
import rtm_context_read as capture
import rtm_trace_suspend_ordinary as general
import torch
from torch import nn

io = capture.io
REG = "1ecbdf6840f09f8535d5f483520b8d19b046c341"
LOCK = "82b4287ab1925359c3c220a9c791630a8f8a7433"
SOURCE = "97f1de513af5c226293d5bbbdbd0c42a2ff4b3ff8aea85db97431199960a3656"
SEEDS = (625402, 625403)
MODELS = {"qwen": 6255, "gemma": 6256}
FIELDS = ("mlpInput", "residual", "gate", "logits")
ARMS = ("joint", "episode", "relation", "off")
WEIGHTS = torch.tensor([0.65, 0.35], dtype=torch.float64)


def signals(a, embeddings):
    # Each current query sees only its own tool's historical prompts.
    hidden = torch.as_tensor(embeddings, dtype=torch.float64).mean(1)
    past = hidden[48:72].reshape(6, 2, 2, -1)[a["family"]]
    difference = past[:, :, 0] - past[:, :, 1]
    offset = hidden[:48, None] - past.mean(2)
    scores = (2 * (offset * difference).sum(-1) / difference.square().sum(-1)).tanh()
    changed = torch.from_numpy(a["history"][..., 1] != a["history"][..., 2])
    change = torch.stack([changed[:, :, :, 0].long(), changed[:, :, :, 1:].sum(3)], 2)
    signs = (change[..., 0] - change[..., 1]).sign()
    if not torch.equal(signs[..., 0], -signs[..., 1]) or (signs == 0).any():
        raise ValueError("Incomplete intervention history")
    cases = torch.from_numpy(a["cases"])
    selected = signs[a["family"]][:, cases, torch.arange(2), 0]
    if selected.shape != (48, 4, 2) or not scores.isfinite().all():
        raise ValueError("Invalid retrieval")
    return scores, selected


def write(w, z, directions):
    delta = (z.float() @ directions)[..., None, :] * w.order[:, None]
    return w.x + 0.1 * w.norm[..., None] * delta


def features(z, signs, base, train):
    raw = (base / base[train].square().mean().sqrt().clamp_min(1e-9))[:, None, None]
    return torch.cat([z, signs * raw, raw.expand(-1, 4, 1)], -1).float()


def schedule(seed, n):
    gen = torch.Generator().manual_seed(seed)
    return torch.cat([torch.randperm(n, generator=gen) for _ in range(10)]).reshape(
        60, 16
    )


def fit(seed, read, index, target, z, external, dim):
    torch.manual_seed(seed)
    d = nn.Parameter(0.1 * torch.randn(2, dim))
    width = (2 * dim - 1) // 7
    nets = [
        nn.Linear(5, 1),
        nn.Sequential(nn.Linear(5, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    opt = [torch.optim.Adam(p, lr=0.03) for p in ([d], *(n.parameters() for n in nets))]
    losses = []
    for batch in schedule(seed, len(index)):
        ids, case = index[batch].T
        w = read(ids)
        x = write(w, z[ids, case], nn.functional.normalize(d, dim=1))
        scores = [adapter.balance(w.read(x)[1])] + [
            m(external[ids, case]).flatten().double() for m in nets
        ]
        row = []
        for y, optimizer in zip(scores, opt, strict=True):
            optimizer.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(y, target[batch])
            if not loss.isfinite():
                raise ArithmeticError("Divergent training")
            loss.backward()
            optimizer.step()
            row.append(loss.item())
        losses.append(row)
    weights = {
        f"ext{i}_" + k: v.detach().numpy()
        for i, m in enumerate(nets)
        for k, v in m.state_dict().items()
    }
    with torch.no_grad():
        ext = torch.stack([m(external).squeeze(-1) for m in nets])
    return nn.functional.normalize(d.detach(), dim=1), {
        "losses": np.array(losses),
        "external": ext.numpy(),
        **weights,
    }


@torch.no_grad()
def live(net, tok, w, ids, prompts, d, z, reference):
    # Exercise both display orders in all four worlds across three unseen tools.
    block = net.model.language_model.layers[-1]
    rows = np.repeat(np.array(ids), 8)
    case = np.tile(np.repeat(np.arange(4), 2), len(ids))
    order = np.arange(len(rows)) % 2
    gaps = []
    for ix, tokens in capture.read.batches(tok, prompts[rows, order]):

        def hook(module, args, ix=ix):
            h = args[0].clone()
            delta = z[rows[ix], case[ix]].float() @ d
            h[:, -1] += (
                0.1
                * h[:, -1].norm(dim=-1, keepdim=True)
                * w.order[order[ix], None]
                * delta
            )
            return (h, *args[1:])

        with block.mlp.register_forward_pre_hook(hook):
            actual = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, w.ids]
                .numpy()
            )
        gaps.extend(abs(reference[rows[ix], case[ix], order[ix]] - actual).max(-1))
    if len(gaps) != 24 or not np.isfinite(gaps).all() or max(gaps) > 0.001:
        raise ValueError("Live check", gaps)
    return len(gaps), float(max(gaps))


@torch.no_grad()
def run_arms(read, d, z, corrected):
    masks = torch.tensor([[1, 1], [1, 0], [0, 1], [0, 0]])
    logits = []
    hidden = []
    gap = ratio = 0.0
    for start in range(0, 48, 8):
        idx = np.arange(start, start + 8)
        w = read(idx)

        def predict(values, w=w, idx=idx):
            x = write(w, values[idx].transpose(0, 1)[None] * masks[:, None, None], d)
            return x, *w.read(x)

        x, h, y = predict(z)
        repeated = predict(corrected)
        if not all(
            torch.equal(old, new) for old, new in zip((x, h, y), repeated, strict=True)
        ):
            raise ValueError("Correction replay failed")
        if not torch.equal(x[3], w.x.expand_as(x[3])) or not y.isfinite().all():
            raise ValueError("Unexpected no-write result")
        gap = max(gap, float((y[3] - w.raw).abs().max()))
        ratio = max(ratio, float(((x - w.x).norm(dim=-1) / w.norm).max()))
        logits.append(y.transpose(1, 2))
        hidden.append(h[0, :, 0])
    if gap > 0.001 or ratio > 0.20001:
        raise ValueError("Frozen controls", gap, ratio)
    ordinary = read(np.arange(72, 96))
    measured = general.measure(
        ordinary.raw.numpy(),
        ordinary.read(ordinary.x)[1].numpy(),
        ordinary.read(write(ordinary, z[:24, 0], d))[1].numpy(),
    )
    if measured["flipCount"][1] or measured["maxLogit"][1] > 0.001:
        raise ValueError("Unrelated control")
    return {
        "logits": torch.cat(logits, 1).numpy(),
        "hidden": torch.stack(hidden).numpy(),
        "directions": d.numpy(),
        **{"general_" + k: v for k, v in measured.items()},
    }, {"offGap": gap, "normRatio": ratio}


def run(name, model, source, out):
    torch.set_num_threads(4)
    dest = out / f"rtm-autoresearch-{MODELS[name]}-prefix-repair-notice-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    a = io.load(source, SOURCE)
    start = perf_counter()
    net, tok, revision, mapped = capture.read.reader(name, model, out)
    versions = [p._version for p in net.parameters()]
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Expected frozen model")
    prompts = np.concatenate([a["current"], a["past"].reshape(24, 2), a["ordinary"]])
    meta, rows = capture.capture(
        net, tok, {"prompts": prompts.ravel(), "records": np.array(["Release:"])}, name
    )
    print("captured", name, len(prompts), perf_counter() - start, flush=True)

    def read(ids):
        idx = np.asarray(ids)[:, None] * 2 + np.arange(2)
        return adapter.TwoWrites(net, name, {k: rows[k][idx] for k in FIELDS}, meta)

    emb = rows["mlpInput"][:144].reshape(72, 2, -1)
    sim, signs = signals(a, emb)
    z = sim[:, None] * signs
    # Replace only the episode receipt with its counterfactual. Restore it
    # from the original log, independently recompute, and replay the tail.
    edit = a["history"].copy()
    edit[:, :, :, 0] = edit[:, ::-1, :, 0].copy()
    _, damage = signals({**a, "history": edit}, emb)
    if not torch.equal(damage, signs * torch.tensor([-1, 1])):
        raise AssertionError("Wrong edit scope")
    edit[:, :, :, 0] = a["history"][:, :, :, 0]
    s, r = signals({**a, "history": edit}, emb)
    restored = s[:, None] * r
    training = np.flatnonzero(a["family"] < 3)
    index = torch.tensor([(i, c) for i in training for c in range(4)])
    target = (
        ((1 - 2 * torch.from_numpy(a["train"]))[:, None, None] * signs[training] + 1)
        / 2
    ).double() @ WEIGHTS
    w = read(np.arange(48))
    external = features(z, signs, adapter.balance(w.raw), training)
    outputs = []
    details = []
    for seed in SEEDS:
        d, values = fit(seed, read, index, target.flatten(), z, external, w.x.shape[-1])
        results, stats = run_arms(read, d, z, restored)
        ids = [np.flatnonzero(a["family"] == j)[0] for j in (3, 4, 5)]
        stats.update(
            seed=seed,
            live=live(net, tok, w, ids, a["current"], d, z, results["logits"][0]),
        )
        outputs.append({**values, **results})
        details.append(stats)
        print("checked", seed, stats, perf_counter() - start, flush=True)
    if versions != [p._version for p in net.parameters()] or any(
        p.grad is not None for p in net.parameters()
    ):
        raise ArithmeticError("Backbone changed")
    io.save(
        dest,
        {
            "run": MODELS[name],
            "registration": REG,
            "lock": LOCK,
            "source": SOURCE,
            "revision": revision,
            "mapped": mapped,
            "details": details,
            "name": name,
            "seconds": perf_counter() - start,
            "arms": ARMS,
            **meta,
            "layout": "Capture: current, anchors, ordinary, by paired order. Logits by seed, arm, current note, linkage case, order, A/B. External scores by seed, architecture, note, case. Hidden states for joint at every eighth note. Damage flips only the episode case and all 192 corrected decisions must replay exactly per seed.",
        },
        {
            "similarity": sim.numpy(),
            "signs": signs.numpy(),
            "damagedSigns": damage.numpy(),
            "features": external.numpy(),
            "target": target.numpy(),
            **{"capture_" + k: rows[k] for k in FIELDS},
            **{k: np.stack([v[k] for v in outputs]) for k in outputs[0]},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:]))

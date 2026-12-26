"""R6335/36. Predict whether an uninspected setting needs another probe.

The second read starts from the frozen representation, conditioned on the
first write score plus one reply. Only the simulator has both labels.
"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_repair_follow_capture as source
import torch
from rtm_prefix_locks import PINS
from rtm_repair_offset_run import balance, bounded, cap, io, old, write
from torch import nn

ARMS = ("internal", "linear", "tanh")
SEEDS = (632802, 632803)


def features(score, conflict, changed, records):
    if records.shape[-1] != 32 or not np.isin(records, (0, 1, 2)).all():
        raise ValueError("Invalid history")
    count = [(records == i).mean(-1) for i in range(3)]
    norm = np.abs(score).clip(max=5)
    confidence = 2 / (1 + np.exp(-norm)) - 1
    bit = 2 * changed.astype(float) - 1
    none, one, both = count
    return np.stack(
        np.broadcast_arrays(
            1.0,
            norm,
            confidence,
            conflict,
            bit,
            none,
            one,
            both,
            norm * bit,
            confidence * bit,
            conflict * bit,
            none * bit,
            one * bit,
            both * bit,
            confidence * both,
            confidence * one,
        ),
        -1,
    ).astype(np.float32)


def prepare(ex, cases, oldscore, newscore, j):
    r, c, h, _ = ex["rows"][j].transpose(2, 0, 1)
    dev = oldscore[r, c, h]
    bits = ex["flipped"][j]
    selected = dev < 0
    reply = np.where(selected, bits[..., 1], bits[..., 0])
    label = np.where(selected, bits[..., 0], bits[..., 1])
    conflict = cases[:, 0] != cases[:, 1]
    x = features(dev, conflict[c], reply, ex["audits"][j, :, None, :])
    t, k, l, _ = ex["testRows"].transpose(2, 0, 1)
    y = features(
        newscore[t, k, l][..., None],
        conflict[k][..., None],
        np.arange(2),
        ex["testAudits"][:, :, None, None, :],
    )
    ids = np.broadcast_to(t[..., None], y.shape[:-1])
    return (
        r.ravel(),
        torch.from_numpy(x.reshape(-1, 16)),
        torch.from_numpy(label.ravel()).double(),
    ), (ids.ravel(), torch.from_numpy(y.reshape(-1, 16)), ids.shape)


def fit(seed, train, read, dim):
    torch.manual_seed(seed)
    rows, x, labels = train
    d = x.shape[1]
    matrix = nn.Parameter(torch.randn(d, dim) * 0.01)
    width = (d * dim - 1) // (d + 2)
    models = [
        nn.Linear(d, 1),
        nn.Sequential(nn.Linear(d, width), nn.Tanh(), nn.Linear(width, 1)),
    ]
    opts = [
        torch.optim.Adam(params, lr=0.003)
        for params in ([matrix], *(m.parameters() for m in models))
    ]
    losses = []
    for batch in np.arange(4096).reshape(128, 32):
        w = read(rows[batch])
        local = x[batch]
        out = w.read(write(w, bounded(local @ matrix)))[1]
        pred = [
            balance(out) - balance(w.raw),
            *(m(local).flatten().double() for m in models),
        ]
        step = []
        for opt, value in zip(opts, pred, strict=True):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(value, labels[batch])
            if not loss.isfinite():
                raise ArithmeticError("Nonfinite training")
            loss.backward()
            opt.step()
            step.append(loss.item())
        losses.append(step)
    params = {
        f"ext{i}_{k}": v.detach().numpy()
        for i, m in enumerate(models)
        for k, v in m.state_dict().items()
    }
    return (
        matrix.detach(),
        models,
        {
            "loss": np.asarray(losses),
            "matrix": matrix.detach().numpy(),
            "labels": labels.numpy(),
            **params,
        },
    )


@torch.no_grad()
def live(net, tok, w, prompts, family, rows, changes, ref):
    # First recorded example per family, both possible answers and displays.
    starts = np.array([np.flatnonzero(family[rows] == i)[0] for i in range(6)])
    ids = (starts[:, None] // 2 * 2 + np.arange(2)).ravel().repeat(2)
    order = np.arange(len(ids)) % 2
    layer = net.model.language_model.layers[-1]
    errors = []
    for ix, tokens in cap.read.batches(tok, prompts[rows[ids], order]):

        def inject(module, args, ix=ix):
            value = args[0].clone()
            value[:, -1] += (
                0.1
                * value[:, -1].norm(dim=-1, keepdim=True)
                * w.order[order[ix], None]
                * changes[ids[ix]]
            )
            return (value, *args[1:])

        with layer.mlp.register_forward_pre_hook(inject):
            out = (
                net(input_ids=tokens, use_cache=False, logits_to_keep=1)
                .logits[:, -1, w.ids]
                .numpy()
            )
        errors.append(abs(out - ref[ids[ix], order[ix]]).max())
    if not np.isfinite(errors).all() or max(errors) > 0.001:
        raise ValueError("Inexact full forward", errors)
    return [len(ids), float(max(errors))]


@torch.no_grad()
def evaluate(net, tok, a, held, general, test, perm, matrix, models):
    rows, x, shape = test
    if not np.array_equal(np.sort(perm), np.arange(len(rows))):
        raise ValueError("Broken shuffle")
    scores = []
    logits = []
    changes = []
    hidden = []
    gap = ratio = 0.0
    for batch in perm.reshape(-1, 64):
        read = held(rows[batch])
        local = x[batch]
        delta = bounded(local @ matrix)
        inputs = write(read, delta)
        h, out = read.read(inputs)
        gap = max(gap, float((read.read(read.x)[1] - read.raw).abs().max()))
        ratio = max(ratio, float(((inputs - read.x).norm(dim=-1) / read.norm).max()))
        if not out.isfinite().all():
            raise ArithmeticError("Invalid prediction")
        # Reversing the selected reply uses the other branch of this same row.
        wrong = batch ^ 1
        if not torch.equal(x[wrong, 4], -local[:, 4]):
            raise ValueError("Corruption check")
        restored = bounded(x[wrong ^ 1] @ matrix)
        h2, out2 = read.read(write(read, restored))
        if not (torch.equal(h, h2) and torch.equal(out, out2)):
            raise ValueError("Restoration mismatch")
        hidden.append(h[:1])
        changes.append(delta)
        logits.append(out)
        scores.append(
            torch.stack(
                [
                    balance(out) - balance(read.raw),
                    *(m(local).flatten().double() for m in models),
                ],
                -1,
            )
        )
    if gap > 0.001 or ratio > 0.10001:
        raise ValueError("Readback error or excess intervention", gap, ratio)
    inv = np.argsort(perm)
    edits = torch.cat(changes)[inv]
    ref = torch.cat(logits)[inv].numpy()
    err = live(net, tok, held([0]), a["current"], a["family"], rows, edits, ref)
    control = old.general.measure(
        general.raw.numpy(),
        general.read(general.x)[1].numpy(),
        general.read(write(general, edits[:24]))[1].numpy(),
    )
    if control["flipCount"][1] or control["maxLogit"][1] > 0.001:
        raise ValueError("Ordinary route failed")
    pred = torch.cat(scores)[inv].T.numpy().reshape(len(ARMS), *shape)
    return {
        "priority": pred,
        "logits": ref.reshape(*shape, 2, 2),
        "hidden": torch.cat(hidden).numpy(),
        "forced": edits[:24].numpy(),
        **{"ordinary_" + k: v for k, v in control.items()},
    }, {
        "live": err,
        "ratio": ratio,
        "gap": gap,
        "restored": len(rows),
        "replyFlips": int((pred[0, ..., 0] != pred[0, ..., 1]).sum()),
    }


def run(name, model, root, out):
    started = perf_counter()
    torch.set_num_threads(4)
    n = source.MODELS[name]
    index = n - 6329
    dest = source.path(out, n + 6, "fit-" + name)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)

    def load(k, tag):
        return io.load(root / f"rtm-autoresearch-{k}-prefix-repair-{tag}.json", PINS[k])

    a = load(6328, "follow-data")
    previous = load(n - 24, "offset-" + name)
    current = load(n, "follow-" + name)
    oldscore = load(6309, "offset-policy")["scores"][index, :, 0]
    newscore = load(6333, "follow-policy")["scores"][index, :, 0]
    ex = load(6334, "follow-examples")
    meta = json.loads(source.path(root, n, name).read_text())
    oldmeta = json.loads(
        (
            root / f"rtm-autoresearch-{n - 24}-prefix-repair-offset-{name}.json"
        ).read_text()
    )
    net, tok, rev, mapped = cap.read.reader(name, model, out)
    if (
        net.training
        or any(p.requires_grad for p in net.parameters())
        or rev != meta["revision"]
        or rev != oldmeta["revision"]
        or meta["question"] != oldmeta["question"]
    ):
        raise ValueError("Wrong revision or tokenizer")
    versions = [p._version for p in net.parameters()]
    general = old.adapter.TwoWrites(
        net,
        name,
        {k: current[k][-48:].reshape(24, 2, current[k].shape[-1]) for k in old.FIELDS},
        meta,
    )

    def reader(v):
        data = {k: v[k][:96].reshape(48, 2, v[k].shape[-1]) for k in old.FIELDS}

        def read(ix):
            return old.adapter.TwoWrites(
                net, name, {k: val[ix] for k, val in data.items()}, meta
            )

        return read

    params = []
    checks = []
    for j, seed in enumerate(SEEDS):
        train, test = prepare(ex, a["cases"], oldscore[j], newscore[j], j)
        begin = perf_counter()
        matrix, models, rows = fit(
            seed, train, reader(previous), current["mlpInput"].shape[-1]
        )
        trained = perf_counter() - begin
        print(name, seed, "trained", trained, flush=True)
        log, check = evaluate(
            net,
            tok,
            a,
            reader(current),
            general,
            test,
            ex["permutation"],
            matrix,
            models,
        )
        params.append({**rows, **log})
        checks.append({"seed": seed, "trainingSeconds": trained, **check})
        print(name, seed, check, perf_counter() - started, flush=True)
    if versions != [p._version for p in net.parameters()]:
        raise ValueError("Changed weights")
    io.save(
        dest,
        {
            "run": n + 6,
            "name": name,
            "registration": source.REG,
            "seconds": perf_counter() - started,
            "revision": rev,
            "mapped": mapped,
            "details": checks,
            "arms": ARMS,
            "sources": [PINS[k] for k in (6309, n - 24, 6328, n, 6333, 6334)],
            "layout": "Priority by seed, method, environment, group, request and observed first change. Internal logits append display and token axes. Hidden states for the first shuffled example per batch. No held topics or current replies used.",
        },
        {k: np.stack([p[k] for p in params]) for k in params[0]},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(arg) for arg in sys.argv[2:]))

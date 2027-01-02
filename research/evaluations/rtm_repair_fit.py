"""R6082/83. Learn separate episode and relation writes on confirmed field repairs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as adapter
import rtm_repair_capture as reader
import rtm_trace_suspend_ordinary as ordinary
import torch
from torch import nn

io = reader.io
REG = reader.REG
SEED = 607901
ARMS = (
    "joint",
    "episodeOnly",
    "relationOnly",
    "off",
    "lexical",
    "projection",
    "logistic",
    "outside",
)


def unpack(a, rows):
    _, index = reader.texts(a)
    np.testing.assert_array_equal(index, rows["reverse"])
    tools = index[:288].reshape(24, 6, 2)
    ordinary_id = index[288:].reshape(24, 2)
    return tools, ordinary_id


def memory(a, rows, index, damaged=False):
    # A positive sign always refers to the field repaired by the first record.
    x = rows["mlpInput"][index].astype(float).mean(2)
    first, second = (1, 0) if damaged else (0, 1)
    line = x[:, first] - x[:, second]
    relative = x[:, 2:] - (x[:, first, None] + x[:, second, None]) / 2
    squared = (line * line).sum(-1)
    value = 2 * np.einsum("ijk,ik->ij", relative, line)
    proj = np.divide(
        value,
        squared[:, None],
        out=np.zeros_like(value),
        where=squared[:, None] > 1e-12,
    )
    episode = a["episode"] * (-1 if damaged else 1)
    return np.stack((episode, proj.clip(-1, 1)), axis=-1).reshape(-1, 2)


def inputs(w, signals, directions):
    shift = signals @ directions
    return (
        w.x[: len(shift)]
        + 0.1 * w.norm[: len(shift), :, None] * w.order[:, None] * shift[:, None, :]
    )


def train(w, signals, target, transform=inputs):
    torch.manual_seed(SEED)
    weight = nn.Parameter(torch.randn(2, w.x.shape[-1]) * 0.1)
    opt = torch.optim.Adam([weight], lr=0.04)
    history = []
    start = perf_counter()
    for _ in range(48):
        opt.zero_grad()
        values = transform(w, signals[:32], nn.functional.normalize(weight, dim=1))
        logits = adapter.balance(w.read(values)[1])
        loss = nn.functional.binary_cross_entropy_with_logits(logits, target.double())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite internal training")
        loss.backward()
        opt.step()
        history.append(loss.item())
    return (
        nn.functional.normalize(weight.detach(), dim=1),
        np.array(history),
        perf_counter() - start,
    )


def external(w, signals, target):
    base = adapter.balance(w.raw).float()
    x = torch.cat(
        (signals, (base / base[:32].square().mean().sqrt().clamp_min(1e-7))[:, None]), 1
    )
    result = {}
    scores = []
    times = {}
    for name in ("logistic", "outside"):
        torch.manual_seed(SEED)
        size = x.shape[1]
        width = (2 * w.x.size(-1) - 1) // (size + 2)
        model = (
            nn.Linear(size, 1)
            if name == "logistic"
            else nn.Sequential(nn.Linear(size, width), nn.Tanh(), nn.Linear(width, 1))
        )
        opt = torch.optim.Adam(model.parameters(), lr=0.04)
        curve = []
        start = perf_counter()
        for _ in range(48):
            opt.zero_grad()
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(x[:32]).flatten(), target
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite external training")
            loss.backward()
            opt.step()
            curve.append(loss.item())
        times[name] = perf_counter() - start
        scores.append(model(x).detach().flatten().double())
        result[name + "Loss"] = np.array(curve)
        result.update(
            {name + "_" + k: t.numpy() for k, t in model.state_dict().items()}
        )
    return scores, result, times


@torch.no_grad()
def intervene(w, signals, broken, directions, restored):
    logits = []
    ratios = []
    states = []
    masks = [
        signals,
        signals * torch.tensor([1.0, 0.0]),
        signals * torch.tensor([0.0, 1.0]),
        torch.zeros_like(signals),
        broken,
        restored,
    ]
    for z in masks:
        u = inputs(w, z, directions)
        h, y = w.read(u)
        logits.append(y)
        states.append(h)
        ratios.append((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max().item())
    y = torch.stack(logits)
    if not torch.equal(states[0], states[-1]) or not torch.equal(y[0], y[-1]):
        raise ValueError("Inexact correction")
    gap = float((y[3] - w.raw).abs().max())
    if gap > 1e-3 or max(ratios) > 0.20001 or not torch.isfinite(y).all():
        raise ValueError("Failed intervention control")
    return y, np.stack([states[i].numpy() for i in (0, 4, 5)]), gap, max(ratios)


@torch.no_grad()
def audit_general(w, signals, directions):
    # Associate the first incident of each function pair with an unrelated prompt.
    v = inputs(w, signals[::4], directions)
    _, off = w.read(w.x)
    _, forced = w.read(v)
    return ordinary.measure(w.raw.numpy(), off.numpy(), forced.numpy())


def run(name, model, root, out, sha):
    torch.set_num_threads(4)
    i = {"qwen": 0, "gemma": 1}[name]
    prefix = "rtm-autoresearch-"
    a = io.load(root / f"{prefix}6079-prefix-repair-data.json", reader.SOURCE)
    source = root / f"{prefix}{6080 + i}-prefix-repair-{name}.json"
    raw = io.load(source, sha)
    m = json.loads(source.read_text())
    dest = out / f"{prefix}{6082 + i}-prefix-repair-fit-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    net, tok, rev, _ = reader.capture.read.reader(name, model, out)
    if (
        m["source"] != reader.SOURCE
        or m["registration"] != REG
        or rev != m["revision"]
        or net.training
        or any(p.requires_grad for p in net.parameters())
    ):
        raise ValueError("Expected same frozen reader")
    versions = [p._version for p in net.parameters()]
    index, ordinary_idx = unpack(a, raw)

    def read(idx):
        return adapter.TwoWrites(net, name, {k: raw[k][idx] for k in reader.FIELDS}, m)

    w = read(index[:, 2:].reshape(-1, 2))
    signals, broken, restored = [
        torch.from_numpy(memory(a, raw, index, b)).float() for b in (False, True, False)
    ]
    torch.testing.assert_close(signals, -broken, rtol=0, atol=1e-6)
    target = torch.from_numpy(a["train"]).float()
    directions, history, elapsed = train(w, signals, target)
    extra, fit, times = external(w, signals, target)
    y, states, err, ratio = intervene(w, signals, broken, directions, restored)
    general = audit_general(read(ordinary_idx), signals, directions)
    if general["flipCount"][1] or general["maxLogit"][1] > 1e-3:
        raise ValueError("Off altered ordinary response")
    score = torch.stack(
        [*adapter.balance(y[:3]), adapter.balance(w.raw), *signals.T.double(), *extra]
    )
    if (
        not torch.isfinite(score).all()
        or versions != [p._version for p in net.parameters()]
        or any(p.grad is not None for p in net.parameters())
    ):
        raise ValueError("Invalid frozen model result")
    # Check original and reversed memory against live transformer interventions.
    selected = [48, 63, 84, 95]
    prompts = a["prompts"][:, 2:].reshape(96, 2)[selected].ravel()
    checks = []
    for j, z in ((0, signals), (4, broken)):
        u = inputs(w, z, directions)[selected].flatten(0, 1).numpy()
        ref = y[j, selected].flatten(0, 1).numpy()
        ids, gaps = adapter.tail.live(
            net, tok, prompts, np.stack([u, u]), np.stack([ref, ref]), w.ids
        )
        checks.append([len(set(ids)), max(gaps)])
    if min(a[0] for a in checks) < 1 or max(a[1] for a in checks) > 1e-3:
        raise ValueError("Live mismatch")
    io.save(
        dest,
        {
            "run": 6082 + i,
            "name": name,
            "source": sha,
            "registration": REG,
            "revision": rev,
            "arms": ARMS,
            "offGap": err,
            "ratio": ratio,
            "live": checks,
            "times": {"joint": elapsed, **times},
            "internal": directions.numel(),
            "external": sum(v.size for k, v in fit.items() if k.startswith("outside_")),
            "layout": "Raw scores favor first field. Logits: joint, episode only, relation only, off, swapped, restored. States: joint, swapped, restored.",
        },
        {
            "score": score.numpy(),
            "signals": signals.numpy(),
            "directions": directions.numpy(),
            "jointLoss": history,
            "logits": y.numpy(),
            "states": states,
            **fit,
            **{"general_" + k: t for k, t in general.items()},
        },
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(x) for x in sys.argv[2:5]), sys.argv[5])

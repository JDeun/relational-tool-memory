"""R6041/42. Fit an online reuse adapter through an immutable final MLP and LM head."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_clause_adapter as base
import rtm_context_read as capture
import torch
from torch import nn

io = capture.io
REG = "a108abc7e864679c4346b6d41e9e73a6bf21440f"
SOURCE = "f02069eea1e90ef551b79ac160ee58848481759a484aea6840596811ef36b368"
SEED = 603904
STEPS = 160
BATCH = 64
LR = 0.01
ARMS = ("joint", "episode", "relation", "off", "outside")


class Writer(nn.Module):
    def __init__(self, width, reader):
        super().__init__()
        self.policy = nn.Sequential(
            nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 4), nn.Tanh()
        )
        self.basis = nn.Parameter(torch.randn(4, reader.x.size(-1)) * 0.1)
        self.reader = reader

    def inputs(self, x):
        w = self.reader
        delta = self.policy(x) @ nn.functional.normalize(self.basis, dim=1)
        return w.x + 0.05 * w.norm[..., None] * w.order[:, None] * delta[:, None, :]

    def forward(self, x):
        return base.balance(self.reader.read(self.inputs(x))[1]).float()


def fit(model, x, y, draw):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    curve = []
    started = perf_counter()
    for idx in draw:
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            model(x[idx]).flatten(), y[idx]
        )
        if not torch.isfinite(loss):
            raise ArithmeticError("Diverged")
        loss.backward()
        optimizer.step()
        curve.append(loss.item())
    return perf_counter() - started, np.array(curve)


def arms(model, other, x, ep):
    episode, rel = x.clone(), x.clone()
    episode[:, ep:] = 0
    rel[:, :ep] = 0
    off = base.balance(model.reader.raw).reshape(-1).expand(len(x))
    return torch.stack(
        [model(x), model(episode), model(rel), off, other(x).flatten()]
    ).double()


@torch.no_grad()
def infer(model, other, x, ep):
    return torch.cat(
        [arms(model, other, part, ep) for part in x.split(128)], dim=1
    ).numpy()


@torch.no_grad()
def correction(net, tok, model, x, prompts):
    w = model.reader
    phases = []
    for part in x:
        u = model.inputs(part)
        h, y = w.read(u)
        phases.append((u, h, y))
    u, h, y = (torch.stack(t) for t in zip(*phases, strict=True))
    if not all(torch.equal(t[0], t[2]) for t in (u, h, y)):
        raise ValueError("Inexact correction")
    zero, raw = w.read(w.x)
    gap = float((raw - w.raw).abs().max())
    ratio = float((torch.linalg.vector_norm(u - w.x, dim=-1) / w.norm).max())
    if gap > 1e-3 or ratio > 0.20001 or not torch.isfinite(zero).all():
        raise ArithmeticError("Activation bound or no-write check failed")
    live = []
    for phase in (0, 1):
        sub = [0, 31, 74, 127]
        inp = u[[2, phase]][:, sub].flatten(1, 2).numpy()
        answer = y[[2, phase]][:, sub].flatten(1, 2).numpy()
        rows, errors = base.tail.live(net, tok, np.tile(prompts, 4), inp, answer, w.ids)
        live.append([len(set(rows)), max(errors)])
    return {
        "offGap": gap,
        "live": live,
        "ratio": ratio,
        "changed": int((h[0] != h[1]).any(-1).any(-1).sum()),
    }, {"state": h.numpy(), "replay": y.numpy()}


def run(
    name,
    model,
    path,
    out,
    *,
    start=6041,
    label="trace",
    source=SOURCE,
    registration=REG,
    replay_prior=False,
):
    torch.set_num_threads(4)
    n = {"qwen": start, "gemma": start + 1}[name]
    out.mkdir(exist_ok=True, parents=True)
    dest = out / f"rtm-autoresearch-{n}-prefix-{label}-{name}.json"
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    arrays = io.load(path, source)
    m = json.loads(path.read_text())
    net, tok, rev, mapped = capture.read.reader(name, model, out)
    if (
        m["registration"] != registration
        or m["revisions"][n - start] != rev
        or net.training
        or any(t.requires_grad for t in net.parameters())
    ):
        raise ValueError("Checkpoint mismatch")
    versions = [t._version for t in net.parameters()]
    before = capture.read.ordinary(net, tok)
    meta, vals = capture.capture(
        net,
        tok,
        {"prompts": arrays["prompts"], "records": np.array(["Transfer:"])},
        name,
    )
    fields = {k: vals[k][None] for k in ("mlpInput", "residual", "gate", "logits")}
    reader = base.TwoWrites(net, name, fields, meta)
    x = {k: torch.from_numpy(a).float() for k, a in arrays.items() if k != "prompts"}
    torch.manual_seed(SEED)
    width = x["trainX"].size(-1)
    inside = Writer(width, reader)
    size = sum(t.numel() for t in inside.parameters())
    units = (size - 1) // (width + 2)
    outside = nn.Sequential(nn.Linear(width, units), nn.Tanh(), nn.Linear(units, 1))
    draw = torch.from_numpy(
        np.random.default_rng(SEED).integers(len(x["trainY"]), size=(STEPS, BATCH))
    )
    train = {}
    times = {}
    for key, policy in (("inside", inside), ("outside", outside)):
        times[key], train[key + "Loss"] = fit(policy, x["trainX"], x["trainY"], draw)
        train.update(
            {key + "_" + k: v.detach().numpy() for k, v in policy.state_dict().items()}
        )
    print("finished training", times, flush=True)
    scores = {}
    for field in ("devX", "query"):
        tick = perf_counter()
        scores[field] = infer(inside, outside, x[field], m["episodeWidth"])
        times[field] = perf_counter() - tick
        if not np.isfinite(scores[field]).all():
            raise ValueError("Nonfinite readout")
    if replay_prior:
        previous = Writer(width, reader)
        previous.load_state_dict({k: x[name + "_" + k] for k in previous.state_dict()})
        tick = perf_counter()
        with torch.no_grad():
            scores["prior"] = (
                torch.cat([previous(a) for a in x["query"].split(128)]).double().numpy()
            )
        times["prior"] = perf_counter() - tick
    status, changed = correction(net, tok, inside, x["revision"], arrays["prompts"])
    if (
        not torch.equal(before, capture.read.ordinary(net, tok))
        or len(before) != 6
        or [t._version for t in net.parameters()] != versions
        or any(t.grad is not None for t in net.parameters())
    ):
        raise ArithmeticError("Frozen checkpoint changed")
    io.save(
        dest,
        {
            "run": n,
            "name": name,
            "revision": rev,
            "mapped": mapped,
            "registration": registration,
            "source": source,
            "arms": ARMS,
            "ordinary": [6, 0],
            "steps": STEPS,
            "batch": BATCH,
            "seed": SEED,
            "lr": LR,
            "internal": size,
            "external": sum(t.numel() for t in outside.parameters()),
            "times": times,
            "question": meta["question"],
            "tailTrainRows": STEPS * BATCH * 2,
            "priorRows": len(x["query"]) * 2 if replay_prior else 0,
            "tailScoreRows": (len(x["query"]) + len(x["devX"])) * 6,
            "layout": "Dev and query are arm x row of two-order raw margins. Replay is before/changed/rebuilt, stream, order, token.",
            **status,
        },
        {**fields, **train, **scores, **changed, "draw": draw.numpy()},
    )


if __name__ == "__main__":
    run(sys.argv[1], *(Path(a) for a in sys.argv[2:]))

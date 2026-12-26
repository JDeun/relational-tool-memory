"""R5674/75. Forward two distinct frozen memories into a last-block interaction."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_confirmation_source_binding_channels as channels
import rtm_carry_online_budget_confirmation_source_fusion_input as ledger
import torch
from rtm_carry_online_budget_confirmation_source_live import Live
from torch.nn import functional as F

REG = "bcc9f3ee91f73252261f9b2eaa89b3f4c5b138b2"
LOCK = "6bbb898c3559a2fdeb1333a69936b42f9a583211ee9b8c11ff848ae5fd298dac"
RUN = {"qwen": 5674, "gemma": 5675}
METHODS = ("hidden", "preMLP", "coefficients", "direct", "individual")
ARMS = (*METHODS, "additive", "removed", "swap", "sham")
LAYOUTS = ("base", "duplicate", "expanded", "corrupt", "restored")
SEEDS = (567400, 567401, 567402)
STEPS = 96
FP = torch.float64


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def init(seed):
    rng = torch.Generator().manual_seed(seed)
    return [
        torch.nn.Parameter(t)
        for t in (
            torch.randn(32, 8, dtype=FP, generator=rng) / 32**0.5,
            torch.randn(32, 8, dtype=FP, generator=rng) / 32**0.5,
            torch.randn(32, dtype=FP, generator=rng) * 0.01,
            torch.tensor(0.0, dtype=FP),
        )
    ]


def normalize(x):
    if x.shape != (5, 32, 32) or x.dtype != FP or not x.isfinite().all():
        raise ValueError("Invalid experience or relation input")
    mean = x[0].mean(0)
    rms = (x[0] - mean).square().mean().sqrt()
    if not rms > 0:
        raise ValueError("Degenerate group")
    return (x - mean) / rms, mean, rms


def write(params, e, r):
    return 0.15 * torch.stack((e @ params[0], r @ params[1]), -1).tanh()


def features(reader, kind, z):
    if kind == "direct":
        a, b = (z / 0.1).unbind(-1)
        return torch.cat((a * b, (a + b) / (2**0.5)), -1)
    return reader.features(z, "hidden" if kind == "individual" else kind)


def score(params, z, h):
    return torch.cat((z.flatten(1) / 0.1, h), -1) @ params[2] + params[3]


def fit(reader, kind, e, r, target, seed):
    if (
        kind not in METHODS
        or e.shape != (32, 32)
        or r.shape != e.shape
        or target.shape != (32,)
    ):
        raise ValueError("Expected canonical training rows")
    params = init(seed)
    opt = torch.optim.Adam(params, lr=0.02)
    history = []
    for _ in range(STEPS):
        opt.zero_grad(set_to_none=True)
        z = write(params, e, e if kind == "individual" else r)
        h = features(reader, kind, z)
        loss = F.binary_cross_entropy_with_logits(score(params, z, h), target)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        history.append((float(loss.detach()), float(norm)))
        opt.step()
    if not np.isfinite(history).all():
        raise ArithmeticError("Nonfinite training")
    return [v.detach() for v in params], np.array(history)


def permutation(method):
    if method not in ("swap", "sham"):
        raise ValueError("Unknown intervention")
    return torch.tensor(
        [
            channels.CASES.index((k, a ^ (method == "sham"), r ^ (method == "swap"), c))
            for k, a, r, c in channels.CASES
        ]
    )


@torch.no_grad()
def predict(reader, params, kind, e, r):
    z = write(params, e, e if kind == "individual" else r)
    h = torch.stack([features(reader, kind, x) for x in z])
    p = score(params, z.flatten(0, 1), h.flatten(0, 1)).sigmoid().reshape(5, 32)
    if not (p.isfinite().all() and h.isfinite().all()):
        raise ArithmeticError("Nonfinite forecast")
    return p, z, h


@torch.no_grad()
def intervene(reader, params, z):
    variants = []
    projections = []
    for name in ARMS[5:]:
        counter = z.clone()
        if name == "removed":
            counter[..., 1] = 0.0
        if name in ("swap", "sham"):
            counter[..., 1] = z[:, permutation(name), :, 1]
        h = (
            torch.zeros(5, 32, 16, dtype=FP)
            if name == "additive"
            else torch.stack([features(reader, "hidden", row) for row in counter])
        )
        variants.append(
            score(params, counter.flatten(0, 1), h.flatten(0, 1))
            .sigmoid()
            .reshape(5, 32)
        )
        projections.append(h)
    return variants, projections


def one_seed(reader, data, i):
    e, r, orig = ledger.inputs(data, i)
    x, mu, sx = normalize(e)
    y, nu, sy = normalize(r)
    target = torch.tensor([c ^ rel for _, _, rel, c in channels.CASES], dtype=FP)
    raw = {
        "experience": e.numpy(),
        "relation": r.numpy(),
        "original": orig.numpy(),
        "center": torch.stack((mu, nu)).numpy(),
        "scale": torch.stack((sx, sy)).numpy(),
    }
    history, parameters, seconds, rows, values, probs = [], [], [], [], [], []
    for method in METHODS:
        begin = perf_counter()
        params, loss = fit(reader, method, x[0], y[0], target, SEEDS[i])
        middle = perf_counter()
        p, z, h = predict(reader, params, method, x, y)
        end = perf_counter()
        seconds.append([middle - begin, end - middle])
        rows.append(z)
        values.append(h)
        probs.append(p)
        parameters.append(torch.cat([t.reshape(-1) for t in params]))
        history.append(loss)
        if method == "hidden":
            extra, more = intervene(reader, params, z)
        print(reader.name, i, method, seconds[-1], flush=True)
    raw.update(
        params=torch.stack(parameters).numpy(),
        writes=torch.stack(rows, 1).numpy(),
        features=torch.stack([*values, *more], 1).numpy(),
        probabilities=torch.stack([*probs, *extra], 1).numpy(),
        loss=np.stack(history),
    )
    # Include canonical and previously unseen expanded writes from every seed.
    return raw, seconds, rows[0][[0, 2], i * 8]


def run(name, model, path, out):
    if sha(path) != LOCK:
        raise ValueError("Unrecognized trained memory")
    reader = Live(name, model, out)
    raw = {
        "run": RUN[name],
        "registration": REG,
        "source": LOCK,
        "seeds": SEEDS,
        "name": name,
        "cases": channels.CASES,
        "arms": ARMS,
        "layouts": LAYOUTS,
    }
    times, probes = [], []
    with np.load(path, allow_pickle=False) as data:
        for i in range(3):
            arrays, costs, probe = one_seed(reader, data, i)
            raw.update({f"s{i}_" + k: v for k, v in arrays.items()})
            times.append(costs)
            probes.append(probe)
    live = reader.finish(torch.cat(probes))
    dest = out / f"rtm-autoresearch-{RUN[name]}-confirmation-source-fusion-{name}.json"
    archive = dest.with_suffix(".npz")
    if not archive.exists():
        with archive.open("xb") as file:
            np.savez_compressed(file, **raw)
    with np.load(archive) as f:
        if set(f.files) != set(raw):
            raise ValueError("Archive key mismatch")
        for k, v in raw.items():
            np.testing.assert_array_equal(f[k], v)
    doc = {
        "run": RUN[name],
        "registration": REG,
        "source": LOCK,
        "raw": sha(archive),
        "backbone": name,
        "arms": ARMS,
        "seeds": SEEDS,
        "layouts": LAYOUTS,
        "steps": STEPS,
        "lr": 0.02,
        "gradientClip": 1.0,
        "seconds": times,
        "live": live,
        "axes": {
            "seconds": "seed method (training,catalog) seconds",
            "prefix": "s0_, s1_, s2_ followed by field",
            "probabilities": "layout arm case",
            "writes": "layout firstFiveArms case head channel",
            "features": "layout arm case projection",
            "params": "firstFiveArms (256 experience weights,256 relation weights,32 output weights,bias)",
            "original": "layout case",
            "center": "channel coordinate",
            "scale": "channel",
            "loss": "firstFiveArms step (BCE,preclip)",
            "experience": "layout case coordinate",
            "relation": "layout case coordinate",
        },
    }
    encoded = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not dest.exists():
        with dest.open("x") as file:
            file.write(encoded)
    locked = json.loads(dest.read_text())
    for k, v in json.loads(encoded).items():
        if k not in ("seconds", "live") and v != locked[k]:
            raise ValueError("Record mismatch")
    print(sha(dest), sha(archive), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for k in ("model", "input", "out"):
        parser.add_argument(k, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.input, args.out)

"""R5629/30. A live recurrent trust state with a frozen last block and ID replay."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

REG = "751c437547462f62d3b2b21f492f93b7aa65711e"
LOCK = "8502b3441e932f04b5cd6eff02478cd2ba97cbd8d6868943b576a66c629fa253"
RUN = {"qwen": 5629, "gemma": 5630}
TRAIN = ("hidden", "preMLP", "direct", "off")
NAMES = (*TRAIN, "cut", "reset")
FP = torch.float64


def init(i):
    rnd = torch.Generator().manual_seed(562900 + i)
    return [
        torch.nn.Parameter(torch.randn(shape, generator=rnd, dtype=FP) * s)
        for shape, s in (
            ((2, 8, 8), 0.05),
            ((16, 8), 0.05),
            ((8, 8), 0.1),
            ((8, 4), 0.1),
        )
    ] + [torch.nn.Parameter(torch.zeros(4, dtype=FP))]


def features(m, t, j):
    if not 0 <= j <= 2 or (m <= 0).any() or ((t < 0) | (t > m)).any():
        raise ValueError("Invalid evidence")
    one = torch.ones_like(t, dtype=FP)
    u = 4 * (t.to(FP) / m - 0.2)
    return torch.stack(
        [one, u, u, m.to(FP) / 16, *[one * (j == i) for i in range(3)], one], -1
    )


def start(n):
    return torch.tensor([0.25, -0.25] * 4, dtype=FP).expand(n, -1)


def advance(live, params, kind, state, x):
    w, u, v = params[:3]
    if kind == "reset":
        state = start(len(x))
    z = torch.stack((x @ w[0], state @ w[1]), -1)
    skip = 0.5 * state + x @ v
    if kind in ("off", "cut"):
        return skip.tanh(), z
    if kind == "direct":
        a, b = (z / 0.1).unbind(-1)
        h = torch.cat([a * b, (a + b) / 2**0.5], -1)
    else:
        h = live.features(z, "hidden" if kind == "reset" else kind)
    return (skip + h @ u).tanh(), z


def read(state, params):
    a = state @ params[3] + params[4]
    return torch.cat([a[:, :1].sigmoid(), a[:, 1:].softmax(-1)], dim=1)


def fit(live, kind, i, data):
    p = init(i)
    opt = torch.optim.Adam(p, lr=0.01)
    m, t, timing, current = (
        torch.from_numpy(data["train_" + k][i]).long()
        for k in ("m", "counts", "timing", "current")
    )
    if m.shape != (96, 32) or (m == 16).any():
        raise ValueError("Unexpected training schedule")
    history = []
    for j in range(96):
        opt.zero_grad(set_to_none=True)
        s = start(32)
        for b in range(3):
            s, _ = advance(live, p, kind, s, features(m[j], t[j, :, b], b))
        a = s @ p[3] + p[4]
        risk = F.binary_cross_entropy_with_logits(a[:, 0], current[j].to(FP))
        time = F.cross_entropy(a[:, 1:], timing[j])
        (risk + time).backward()
        norm = torch.nn.utils.clip_grad_norm_(p, 1, error_if_nonfinite=True)
        history.append([float(risk.detach()), float(time.detach()), float(norm)])
        opt.step()
    return [a.detach() for a in p], np.array(history)


@torch.no_grad()
def catalog(live, params, kind, grid):
    # Each prefix is evaluated only once. No duplicate suffix has different data.
    state = start(1)
    first = 2 if kind == "reset" else 0
    for j in range(first, 3):
        count = torch.arange(17).repeat(len(state))
        x = features(torch.full_like(count, 16), count, j)
        prev = state.repeat_interleave(17, dim=0)
        state = torch.cat(
            [
                advance(live, params, kind, prev[k : k + 96], x[k : k + 96])[0]
                for k in range(0, len(x), 96)
            ]
        )
    if kind == "reset":
        state = state[grid[:, 2]]
    return state, read(state, params)


def replay(live, p, ledger, *, prefix=None):
    state = start(len(ledger[0])) if prefix is None else prefix
    states, signals = [], []
    for j in range(0 if prefix is None else 1, 3):
        if j in ledger:
            t = ledger[j]
            state, z = advance(
                live, p, "hidden", state, features(torch.full_like(t, 16), t, j)
            )
            signals.append(z)
        states.append(state)
    return states, read(state, p), signals


@torch.no_grad()
def audit(live, p, grid, clean, pred):
    ids = torch.linspace(0, len(grid) - 1, 32, dtype=FP).long()
    ledger = {j: x.clone() for j, x in enumerate(grid[ids].T)}
    orig, ref, z = replay(live, p, ledger)
    anchor = orig[0]

    def error(a, b):
        return float(abs(a - b).max())

    errors = {
        "cleanState": error(orig[-1], clean[ids]),
        "cleanPrediction": error(ref, pred[ids]),
    }
    original = ledger[1].clone()
    ledger[1] = 16 - original
    raw = {"ids": ids, "clean": ref, "cleanStates": torch.stack(orig)}
    for name in ("corrupt", "retract", "restore"):
        if name == "retract":
            del ledger[1]
        if name == "restore":
            ledger[1] = original
        state, prob, _ = replay(live, p, ledger, prefix=anchor)
        full, expected, _ = replay(live, p, ledger)
        errors[name + "State"] = error(state[-1], full[-1])
        errors[name + "Prediction"] = error(prob, expected)
        raw[name], raw[name + "States"] = prob, torch.stack(full)
    errors["recoveredState"] = error(raw["restoreStates"], raw["cleanStates"])
    errors["recoveredPrediction"] = error(raw["restore"], ref)
    change = error(raw["corrupt"], ref)
    if not max(errors.values()) < 1e-8 or change <= 1e-10:
        raise ArithmeticError((errors, change))
    return (
        {"errors": errors, "changed": change},
        {k: v.numpy() for k, v in raw.items()},
        z[2][:2],
    )


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def inputs(path):
    if sha(path) != LOCK:
        raise ValueError("Unregistered training input")
    with np.load(path) as f:
        if str(f["registration"]) != REG or int(f["run"]) != 5628:
            raise ValueError("Wrong source")
        data = {
            k: f[k]
            for k in (
                "train_counts",
                "train_m",
                "train_current",
                "train_timing",
                "grid",
            )
        }
    np.testing.assert_array_equal(data["grid"], list(product(range(17), repeat=3)))
    return data


def run(name, model, path, out, *, distill=False):
    from rtm_carry_online_budget_confirmation_source_live import Live

    data = inputs(path)
    grid = torch.from_numpy(data["grid"]).long()
    live = Live(name, model, out)
    print("ready", name, live.rms, flush=True)
    start_time = perf_counter()
    if distill:
        from rtm_carry_online_budget_confirmation_source_distill import fit as train

        run_id = {"qwen": 5632, "gemma": 5633}[name]
        registration = "248c5adae8ad10873c2edb074cf48b0a7888b00c"
        variant = "distilled"
    else:
        train, run_id, registration, variant = fit, RUN[name], REG, "recurrent"
    tag = f"rtm-autoresearch-{run_id}-confirmation-source-{variant}-{name}"
    dst = out / (tag + ".json")
    archive = dst.with_suffix(".npz")
    raw = {
        "registration": registration,
        "name": name,
        "run": run_id,
        "names": NAMES,
        "grid": grid.numpy(),
    }
    stats = []
    audits = []
    probes = []
    for i in range(3):
        trained = {}
        costs = {}
        states = []
        probabilities = []
        for k in NAMES:
            t = perf_counter()
            if k in TRAIN:
                param, loss = train(live, k, i, data)
                raw[f"loss_{i}_{k}"] = loss
                for j, v in enumerate(param):
                    raw[f"param_{i}_{k}_{j}"] = v.numpy()
                trained[k] = param
            else:
                param = trained["hidden"]
            dt = perf_counter() - t
            t = perf_counter()
            state, pred = catalog(live, param, k, grid)
            costs[k] = [dt, perf_counter() - t]
            if not (torch.isfinite(state).all() and torch.isfinite(pred).all()):
                raise ArithmeticError("Non-finite forecast")
            if k == "hidden":
                audit_doc, samples, probe = audit(live, param, grid, state, pred)
                audits.append(audit_doc)
                raw.update({f"audit_{i}_{key}": v for key, v in samples.items()})
                probes.append(probe)
            states.append(state.numpy())
            probabilities.append(pred.numpy())
            print(i, k, costs[k], flush=True)
        stats.append(costs)
        raw["states_" + str(i)] = np.stack(states)
        raw["predictions_" + str(i)] = np.stack(probabilities)
    live_doc = live.finish(torch.cat(probes))
    if not archive.exists():
        with archive.open("xb") as fp:
            np.savez_compressed(fp, **raw)
    with np.load(archive) as f:
        assert set(f.files) == set(raw)
        for key, value in raw.items():
            np.testing.assert_array_equal(f[key], value)
    doc = {
        "run": run_id,
        "source": LOCK,
        "registration": registration,
        "backbone": name,
        "raw": sha(archive),
        "arms": NAMES,
        "seeds": 3,
        "costs": stats,
        "correction": audits,
        "live": live_doc,
        "fp64": True,
        "training": {
            "steps": 96,
            "batch": 32,
            "lr": 0.01,
            "clip": 1,
            "seedOffset": 562900,
            "activeParameters": {
                "hidden": 356,
                "preMLP": 356,
                "direct": 356,
                "off": 100,
            },
        },
        "axes": {
            "predictions": "arm row (high, none, afterFirst, afterSecond)",
            "states": "arm row state",
            "costs": "seed arm (train incl backward, catalog) seconds",
            "loss": "step (current, timing, preclip gradient norm)",
        },
        "secondsAfterLoad": perf_counter() - start_time,
    }
    if not dst.exists():
        with dst.open("x") as fp:
            fp.write(
                json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":"))
                + "\n"
            )
    previous = json.loads(dst.read_text())
    for k, value in doc.items():
        if k not in ("costs", "live", "secondsAfterLoad"):
            assert json.loads(json.dumps(value)) == previous[k]
    print(sha(dst), sha(archive))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=RUN)
    for arg in ("model", "input", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--distill", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    run(args.name, args.model, args.input, args.out, distill=args.distill)

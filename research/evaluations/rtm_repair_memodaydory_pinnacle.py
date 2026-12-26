"""PINNACLE. Condition the entire relation computation on denied permission."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import rtm_repair_memodaydory_azimuth as az
import rtm_repair_memodaydory_transit as t
import torch
from rtm_repair_memodaydory_azimuth import g, k, require, s
from rtm_repair_memodaydory_clipper import (
    COUNT,
    WARM,
    WIDTH,
    digest,
    metrics,
    peak,
    sha,
)

SEED = az.RESERVE
EDIT = 32
METHODS = ("eager", "defer", "exact", "nonlinear", "linear", "population")
Q = 7 / 8


def schedule():
    return [(r + 1, m) for r in range(3) for m in METHODS[2 * r :] + METHODS[: 2 * r]]


def data(grading=False):
    sigma, log = k.data(SEED, False)
    rng = torch.Generator().manual_seed(SEED * 100 + 51)
    p, h = k.hidden(sigma, 2, rng)
    noise = torch.rand(*p.shape, 4, generator=rng, dtype=g.DT)
    z = (noise[..., 0] < p) ^ (noise[..., 1] < 0.125) ^ h
    e = (noise[..., 2] < 0.125) ^ h
    permission = noise[..., 3] < Q
    packet = (
        log.reshape(4, WIDTH, 8, 2, 2),
        permission.reshape(4, WIDTH, 2),
        torch.stack([z, e], -1).long().reshape(4, WIDTH, 2, 2),
    )
    if not grading:
        return packet
    gen = torch.Generator().manual_seed(SEED * 100 + 52)
    return packet, (torch.rand(*p.shape, generator=gen, dtype=g.DT) < p).long().reshape(
        4, WIDTH, 2
    )


def amend(old):
    fresh = old[:EDIT].clone()
    fresh[:, 0, 1, 0] ^= 1
    return fresh


def select(model, key):
    raw = json.loads(Path(model).read_text())[str(SEED)]["regret"][key]
    return torch.tensor(raw, dtype=g.DT)


def engine(model, method):
    if method == "population":
        law = k.laws(k.GRID).log().T.contiguous()
        return lambda freq: (freq @ law).softmax(1) @ k.GRID * (18 / 128)
    if method == "linear":
        weights = select(model, "linear").view(6, 4)
        direction = (weights[:, 1] - weights[:, 0]) / (8 * 16)
        return lambda freq: freq @ direction
    theta = select(model, "nonlinear" if method == "nonlinear" else "matrix")
    last = theta[76:].view(10, 4)
    diff = (last[:, 1] - last[:, 0]) / 16
    net = None if method == "nonlinear" else g.network(SEED)

    def infer(freq):
        x, cal = k.features(freq)
        whole = torch.cat((x, cal), 1)
        if method == "nonlinear":
            second = s.direct(whole, theta)
            route = s.redirect(second, cal, theta, "nonlinear")
        else:
            mem = g.memory(net, x)
            key = "exact" if method == "exact" else "matrix"
            parts = s.factors(whole, theta, key)
            state = mem.previous.state
            if key != "exact":
                state = state + s.materialize(parts)
            first = s.read(net, mem, state, parts, key)
            route = s.redirect(first, cal, theta, key)
            query = s.next_query(net, mem, s.position(net, route))
            second = s.read(net, query, state, parts, key)
        return second @ diff[:8] + route * diff[8] + diff[9]

    return infer


def reply(infer, eager, old, permit, signals):
    # At q=7/8 the first decision is always Z for centered scores.
    if eager:
        delta = infer(k.counts(old))
    z = signals[:, 0].clone()
    yes = permit.nonzero().flatten()
    no = (~permit).nonzero().flatten()
    pred = z.clone()
    pred[yes] ^= signals[yes, 1]
    if no.numel():
        d = delta[no] if eager else infer(k.counts(old[no]))
        pred[no] = torch.where(d.abs() <= 1e-12, 0, z[no] ^ (d > 0))
    return torch.stack((pred, torch.ones_like(pred), 2 * permit), 1)


def cycle(fit, method, old, bits, signals):
    t0 = clock()
    before = reply(fit, method == "eager", old, bits[:, 0], signals[:, 0])
    t1 = clock()
    changed = amend(old)
    t2 = clock()
    after = reply(fit, method == "eager", changed, bits[:EDIT, 1], signals[:EDIT, 1])
    t3 = clock()
    return torch.cat((before, after)), [t1 - t0, t2 - t1, t3 - t2]


def worker(model, source, method):
    fit = engine(model, method)
    with np.load(source, allow_pickle=False) as packet:
        old, bits, signals = [
            torch.from_numpy(packet[k]) for k in ("old", "bits", "signals")
        ]
    hashes = {
        "model": sha(model),
        "code": sha(__file__),
        "input": digest(old, bits, signals),
    }
    pre = peak()
    output = torch.empty(WARM + COUNT, WIDTH + EDIT, 3, dtype=torch.long)
    for i in range(WARM):
        output[i] = cycle(fit, method, old[i], bits[i], signals[i])[0]
    ready = peak()
    times, parts = [], []
    t0 = clock()
    for i in range(COUNT):
        start = clock()
        j = i % 4
        trace, segments = cycle(fit, method, old[j], bits[j], signals[j])
        output[WARM + i] = trace
        times.append(clock() - start)
        parts.append(segments)
    elapsed = clock() - t0
    high = peak()
    return {
        **hashes,
        **metrics(elapsed, times, [pre, ready, high]),
        "parts": parts,
        "trace": digest(output),
    }


def measure(model):
    require(
        sys.platform == "darwin" and (WIDTH, WARM, COUNT) == (128, 2, 24),
        "Measurement environment",
    )
    runs = []
    with Path(model).open("rb") as guard, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(guard, fcntl.LOCK_NB | fcntl.LOCK_EX)
        old, bits, signals = data()
        packet = Path(tmp) / "observed.npz"
        np.savez(packet, old=old.numpy(), bits=bits.numpy(), signals=signals.numpy())
        for r, m in schedule():
            raw = subprocess.check_output(
                [sys.executable, __file__, "worker", model, str(packet), m]
            )
            runs.append({"round": r, "method": m, **json.loads(raw)})
    return {
        "runs": runs,
        "threads": torch.get_num_threads(),
        "os": platform.mac_ver()[0],
        "cpu": platform.machine(),
        "numpy": np.__version__,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "warm": WARM,
        "count": COUNT,
    }


def reference(model, method, old, bits, signals):
    changed = old[:, :EDIT].clone()
    changed[:, :, 0, 1, 0] ^= 1
    merged = torch.cat([old, changed], 1).flatten(0, 1)
    freq, mem, cal = t.a.prepare(g.network(SEED), merged)
    if method == "population":
        y = t.gains(k.posterior(freq))
    else:
        key = method if method in ("nonlinear", "linear") else "matrix"
        theta = select(model, key)
        y = t.center(
            az.contrasts(
                g.network(SEED),
                mem,
                cal,
                freq,
                theta,
                "literal" if key == "matrix" else key,
            )
            / 16
        )
    code = t.choose(y, Q, "F")
    require(bool((code != 0).all()), "initial decision")
    permit = torch.cat([bits[:, :, 0], bits[:, :EDIT, 1]], 1).flatten()
    observed = torch.cat([signals[:, :, 0], signals[:, :EDIT, 1]], 1).flatten(0, 1)
    probes = torch.zeros(len(code), 2, 2, dtype=torch.long)
    probes[:, 0, 0], probes[:, 1, 1] = observed.unbind(-1)
    return t.trace(code, probes, permit, "F").view(4, WIDTH + EDIT, 3)


def assess(output, labels):
    target = torch.cat([labels[:, :, 0], labels[:, :EDIT, 1]], 1)
    ok = target == output[:, :, 0]
    return {
        "F": int(ok.sum()),
        "edits": 4 * EDIT,
        "editedF": int(ok[:, WIDTH:].sum()),
        "checks": int((output[..., 1:] != 0).sum()),
        "deferredRows": int((output[:, :, 2] == 0).sum()),
        "requests": ok.numel(),
    }


def check(model, file):
    (old, bits, signals), labels = data(True)
    runs = json.loads(Path(file).read_text())["runs"]
    require([(r["round"], r["method"]) for r in runs] == schedule(), "Order")
    refs = {}
    for m in ("eager", "nonlinear", "linear", "population"):
        output = reference(model, m, old, bits, signals)
        trace = digest(torch.cat([output[:WARM], output.repeat(COUNT // 4, 1, 1)]))
        refs[m] = {"trace": trace, **assess(output, labels)}
    for key in ("defer", "exact"):
        refs[key] = refs["eager"]
    for j in runs:
        require(
            j["model"] == sha(model)
            and j["code"] == sha(__file__)
            and j["input"] == digest(old, bits, signals),
            "Input mismatch",
        )
        require(j["trace"] == refs[j["method"]]["trace"], "Decision mismatch")
        stats = metrics(j["total"], j["batches"], j["peaks"])
        require(all(j[k] == v for k, v in stats.items()), "Metric mismatch")
        require(
            len(j["parts"]) == COUNT
            and all(
                len(a) == 3 and min(a) > 0 and sum(a) <= b
                for a, b in zip(j["parts"], j["batches"])
            ),
            "Parts",
        )
    return {"matched": len(runs), "reference": refs, "sealed": sha(file)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        result = {"worker": worker, "measure": measure, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
        print(json.dumps(result, sort_keys=True, allow_nan=False))

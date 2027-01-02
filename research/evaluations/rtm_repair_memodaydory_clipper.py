"""CLIPPER. Paired resource diagnostic on fresh tools with a historical correction."""

import fcntl
import hashlib
import json
import platform
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter_ns as clock

import numpy as np
import rtm_repair_memodaydory_caravel as c
import torch
from rtm_repair_memodaydory_caravel import f, g
from rtm_repair_memodaydory_galleon import require

SEED = 1601105
WIDTH = 128
EDIT = 16
METHODS = ("matrix", "exact", "nonlinear", "linear", "population")
KINDS = ("F", "joint")
WARM = 2
COUNT = 24


def schedule():
    return [
        (r + 1, key) for r in range(3) for key in METHODS[2 * r :] + METHODS[: 2 * r]
    ]


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def digest(*arrays):
    h = hashlib.sha256()
    for x in arrays:
        h.update(x.contiguous().numpy().tobytes())
    return h.hexdigest()


def data(grading=False):
    family = g.families(SEED, 512, 512)
    old = g.collect(family, 64, SEED * 100 + 71)
    rng = torch.Generator().manual_seed(SEED * 100 + 72)
    law = g.states(family, 4, rng)
    p, e = law.unbind(2)
    u = torch.rand(*p.shape, 2, 3, dtype=g.DT, generator=rng)
    z = (u[..., 0] < p[..., None]) ^ (u[..., 1] < e[..., None])
    bits = torch.stack((z, u[..., 2] < e[..., None]), -1).long()
    packet = (old.reshape(4, WIDTH, 64, 2, 2), bits.reshape(4, WIDTH, 4, 2, 2))
    if not grading:
        return packet
    noise = torch.rand(
        law.shape, dtype=g.DT, generator=torch.Generator().manual_seed(SEED * 100 + 73)
    )
    a, b = (noise < law).long().unbind(2)
    return packet, (a * 2 + (a ^ b)).reshape(4, WIDTH, 4)


def prepare(model, method):
    net = g.network(SEED)
    theta = c.trained(model, SEED)
    basis = g.instruments()
    base = None
    if method == "population":
        atoms = g.grid()
        base = (atoms, (atoms @ g.emission()).log().T.contiguous())

    def infer(counts):
        if method == "population":
            return g.population(counts, base)
        if method == "linear":
            return g.predict(None, counts, theta[method], method)
        x = g.statistics(counts, basis)
        if method == "nonlinear":
            t = theta[method]
            a, b = x[:, :2].unbind(-1)
            mu = torch.stack(
                (a, b, a * b, a * a, b * b, torch.ones_like(a), a.abs(), b.abs()), 1
            )
            hidden = (x @ t[:24].view(8, 3) + t[24:27]).tanh() @ t[27:51].view(3, 8)
            return (torch.cat([mu, hidden], 1) @ t[52:].view(16, 6)).softmax(-1)
        return g.estimate(net, g.memory(net, x), theta["matrix"], method)

    return infer


def amend(old):
    new = old[:EDIT].clone()
    new[:, 0, 1, 0] ^= 1
    return new


def replies(weights, signals):
    index = torch.arange(len(weights))
    return torch.stack(
        [
            f.apply(f.plan(weights, k), index, signals[:, j])
            for j, k in enumerate(KINDS)
        ],
        1,
    )


def cycle(infer, old, signals):
    ts = [clock()]
    prob = infer(g.history(old))
    ts.append(clock())
    first = replies(prob, signals[:, :2])
    ts.append(clock())
    changed = infer(g.history(amend(old)))
    ts.append(clock())
    last = replies(changed, signals[:EDIT, 2:])
    ts.append(clock())
    return torch.cat((first, last)), [t - s for t, s in zip(ts[1:], ts)]


def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def metrics(total, times, peaks):
    require(
        len(times) == COUNT and sum(times) <= total and peaks == sorted(peaks),
        "Invalid clock or RSS",
    )
    return {
        "total": total,
        "median": median(times),
        "p95": sorted(times)[22],
        "batches": times,
        "peaks": peaks,
        "extra": peaks[2] - peaks[0],
    }


def worker(model, source, method):
    infer = prepare(model, method)
    with np.load(source, allow_pickle=False) as saved:
        old, probes = [torch.from_numpy(saved[k]) for k in ("old", "probes")]
    hashes = {"model": sha(model), "code": sha(__file__), "input": digest(old, probes)}
    pre = peak()
    outputs = torch.empty((WARM + COUNT, WIDTH + EDIT, 2, 3), dtype=torch.long)
    for i in range(WARM):
        outputs[i] = cycle(infer, old[i], probes[i])[0]
    ready = peak()
    times, stages = [], []
    start = clock()
    for i in range(COUNT):
        now = clock()
        out, parts = cycle(infer, old[i % 4], probes[i % 4])
        outputs[i + WARM] = out
        times.append(clock() - now)
        stages.append(parts)
    elapsed = clock() - start
    high = peak()
    return {
        **hashes,
        **metrics(elapsed, times, [pre, ready, high]),
        "parts": stages,
        "trace": digest(outputs),
    }


def measure(model):
    require(sys.platform == "darwin", "RSS units")
    runs = []
    with Path(model).open("rb") as guard, tempfile.TemporaryDirectory() as tmp:
        fcntl.flock(guard, fcntl.LOCK_NB | fcntl.LOCK_EX)
        old, probes = data()
        tmpfile = Path(tmp) / "observed.npz"
        np.savez(tmpfile, old=old.numpy(), probes=probes.numpy())
        for rep, method in schedule():
            raw = subprocess.check_output(
                [sys.executable, __file__, "worker", model, str(tmpfile), method]
            )
            runs.append({"round": rep, "method": method, **json.loads(raw)})
    return {
        "runs": runs,
        "threads": torch.get_num_threads(),
        "cpu": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "warm": WARM,
        "count": COUNT,
    }


def reference(model, method, old, probes):
    # Recompute all contexts, using literal forward recurrent steps for matrix.
    original = old.flatten(0, 1)
    changed = old.clone()
    changed[:, :EDIT, 0, 1, 0] ^= 1
    counts = g.history(torch.cat([original, changed.flatten(0, 1)]))
    theta = c.trained(model, SEED)
    net = g.network(SEED)
    if method == "matrix":
        weights = g.estimate(
            net, g.memory(net, g.statistics(counts)), theta[method], method, True
        )
    else:
        weights = g.predict(
            net, counts, theta.get("matrix" if method == "exact" else method), method
        )
    a, b = weights.chunk(2)
    x = probes.flatten(0, 1)
    before = replies(a, x[:, :2]).reshape(4, WIDTH, 2, 3)
    after = replies(b, x[:, 2:]).reshape(4, WIDTH, 2, 3)
    return torch.cat([before, after[:, :EDIT]], 1)


def assess(output, targets):
    answers = torch.cat([targets[:, :, :2], targets[:, :EDIT, 2:]], 1)
    h = output[:, :, 0, 0] == answers[:, :, 0] // 2
    j = c.hits(output[:, :, 1, 0].flatten(), answers[:, :, 1].flatten())
    return {
        "F": int(h.sum()),
        "H": int(j.sum()),
        "J": int(j.all(-1).sum()),
        "checks": int((output[..., 1:] != 0).sum()),
        "correctBits": int(h.sum() + j.sum()),
        "requests": 2 * h.numel(),
        "bits": 3 * h.numel(),
    }


def check(model, file):
    (old, probes), targets = data(True)
    records = json.loads(Path(file).read_text())
    jobs = records["runs"]
    require([(j["round"], j["method"]) for j in jobs] == schedule(), "Schedule")
    refs = {}
    for method in METHODS:
        out = reference(model, method, old, probes)
        trace = digest(torch.cat([out[:WARM], out.repeat(COUNT // 4, 1, 1, 1)]))
        refs[method] = {"trace": trace, **assess(out, targets)}
    require(refs["matrix"] == refs["exact"], "Expansion")
    for j in jobs:
        require(
            j["model"] == sha(model)
            and j["code"] == sha(__file__)
            and j["input"] == digest(old, probes),
            "Input",
        )
        require(j["trace"] == refs[j["method"]]["trace"], "Output")
        stat = metrics(j["total"], j["batches"], j["peaks"])
        require(all(j[k] == v for k, v in stat.items()), "Stats")
        require(
            len(j["parts"]) == COUNT
            and all(
                len(r) == 4 and min(r) > 0 and sum(r) <= t
                for r, t in zip(j["parts"], j["batches"])
            ),
            "Stages",
        )
    return {"sealed": sha(file), "matched": len(jobs), "reference": refs}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        report = {"worker": worker, "measure": measure, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
        print(json.dumps(report, sort_keys=True, allow_nan=False))

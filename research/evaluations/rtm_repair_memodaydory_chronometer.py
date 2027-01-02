"""CHRONOMETER. Fresh calibration edits with two conditional Dory queries."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np
import rtm_repair_memodaydory_schooner as sc
import rtm_repair_memodaydory_wherry as w
import torch
from rtm_repair_memodaydory_clipper import (
    COUNT,
    WARM,
    WIDTH,
    digest,
    metrics,
    peak,
    sha,
)
from rtm_repair_memodaydory_wherry import f, g, l, p, require, s

SEED = 1610105
EDIT = 32
METHODS = ("rebuild", "keep", "fold", "exact", "nonlinear", "population")


def schedule():
    return [(r + 1, m) for r in range(3) for m in METHODS[2 * r :] + METHODS[: 2 * r]]


def data(grading=False):
    scene = l.context(SEED, False)
    rng = torch.Generator().manual_seed(SEED * 100 + 51)
    pbit, error = g.states(scene.family, 4, rng).unbind(-1)
    shift = (
        torch.rand(pbit.shape, generator=rng, dtype=g.DT) < l.GRID[scene.world, 1, None]
    )
    noise = torch.rand(len(pbit), 4, 2, 3, generator=rng, dtype=g.DT)
    truth = noise[..., 0] < pbit[:, :, None]
    raw = truth ^ (noise[..., 1] < error[:, :, None]) ^ shift[:, :, None]
    ref = (noise[..., 2] < error[:, :, None]) ^ shift[:, :, None]
    obs = torch.stack([raw, ref], -1).long()
    packet = (
        scene.log.reshape(4, WIDTH, 64, 2, 2),
        scene.signals["single"].reshape(4, WIDTH, 8),
        obs.reshape(4, WIDTH, 4, 2, 2),
    )
    if not grading:
        return packet
    y = torch.rand(
        len(pbit),
        4,
        2,
        dtype=g.DT,
        generator=torch.Generator().manual_seed(SEED * 100 + 52),
    )
    a = y[..., 0] < pbit
    b = a ^ (y[..., 1] < error) ^ shift
    return packet, (2 * a.long() + b.long()).reshape(4, WIDTH, 4)


def amend(bits):
    fresh = bits[:EDIT].clone()
    fresh[:, 0] ^= 1
    return fresh


def means(x):
    a, b = x[:, :2].unbind(-1)
    return torch.stack(
        [a, b, a * b, a * a, b * b, torch.ones_like(a), a.abs(), b.abs()], 1
    )


def engine(model, method):
    net = g.network(SEED)
    theta = w.trained(model, SEED)
    basis = g.instruments()
    base = None
    if method == "population":
        atoms = g.grid()
        base = (atoms, (atoms @ g.emission()).log().T.contiguous())
        l.table(False)

    def encode(log):
        counts = g.history(log)
        if method == "population":
            return g.population(counts, base)
        x = g.statistics(counts, basis)
        if method == "nonlinear":
            return x
        mem = g.memory(net, x)
        return sc.fold(net, mem) if method in ("fold", "exact") else mem

    def predict(payload, bits):
        if method == "population":
            return payload, l.risk(bits, False)
        cal = l.features(bits, False)
        if method == "nonlinear":
            t = theta["nonlinear"]
            y = s.direct(torch.cat((payload, cal), 1), t)
            out = s.finish(means(payload), y, y, s.redirect(y, cal, t, "nonlinear"), t)
        elif method in ("fold", "exact"):
            out = sc.predict(
                net,
                payload,
                cal,
                theta["matrix"],
                "exact" if method == "exact" else "matrix",
            )
        else:
            out = s.predict(net, payload, cal, theta["matrix"], "matrix")
        return out.mixture, out.hazard

    return encode, predict


def replies(weights, hazard, events):
    index = torch.arange(len(weights))
    return torch.stack(
        [
            f.apply(p.policy(weights, hazard, k), index, events[:, i])
            for i, k in enumerate(("F", "joint"))
        ],
        1,
    )


def cycle(fit, method, old, bits, signals):
    encode, predict = fit
    ts = [clock()]
    payload = encode(old)
    ts.append(clock())
    first = replies(*predict(payload, bits), signals[:, :2])
    ts.append(clock())
    if method == "rebuild":
        payload = old[:EDIT]
    elif method in ("nonlinear", "population"):
        payload = payload[:EDIT].clone()
    else:
        payload = sc.first(payload, EDIT)
    ts.append(clock())
    if method == "rebuild":
        payload = encode(payload)
    params = predict(payload, amend(bits))
    ts.append(clock())
    second = replies(*params, signals[:EDIT, 2:])
    ts.append(clock())
    return torch.cat([first, second]), [t - u for t, u in zip(ts[1:], ts)]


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
    output = torch.empty(WARM + COUNT, WIDTH + EDIT, 2, 3, dtype=torch.long)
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
    changed = bits.clone()
    changed[:, :EDIT, 0] ^= 1
    calbits = torch.cat([bits.flatten(0, 1), changed.flatten(0, 1)])
    counts = g.history(old.flatten(0, 1)).repeat(2, 1)
    if method == "population":
        mix, h = g.population(counts), l.risk(calbits, False)
    else:
        net = g.network(SEED)
        theta = w.trained(model, SEED)
        mem = g.memory(net, g.statistics(counts))
        key = "nonlinear" if method == "nonlinear" else "literal"
        out = w.build(net, mem, l.features(calbits, False), theta, key)
        mix, h = out.mixture, out.hazard
    x = signals.flatten(0, 1)
    split = len(x)
    before = replies(mix[:split], h[:split], x[:, :2]).view(4, WIDTH, 2, 3)
    after = replies(mix[split:], h[split:], x[:, 2:]).view(4, WIDTH, 2, 3)
    return torch.cat([before, after[:, :EDIT]], 1)


def assess(output, labels):
    target = torch.cat([labels[:, :, :2], labels[:, :EDIT, 2:]], 1)
    single = output[:, :, 0, 0] == target[:, :, 0] // 2
    joint = w.c.hits(output[:, :, 1, 0].flatten(), target[:, :, 1].flatten())
    return {
        "F": int(single.sum()),
        "H": int(joint.sum()),
        "J": int(joint.all(-1).sum()),
        "checks": int((output[..., 1:] != 0).sum()),
        "calibrations": 4 * WIDTH * 8,
        "correctBits": int(single.sum() + joint.sum()),
        "requests": single.numel() * 2,
        "bits": single.numel() * 3,
    }


def check(model, file):
    (old, bits, signals), labels = data(True)
    runs = json.loads(Path(file).read_text())["runs"]
    require([(r["round"], r["method"]) for r in runs] == schedule(), "Order")
    refs = {}
    for m in ("keep", "nonlinear", "population"):
        output = reference(model, m, old, bits, signals)
        trace = digest(torch.cat([output[:WARM], output.repeat(COUNT // 4, 1, 1, 1)]))
        refs[m] = {"trace": trace, **assess(output, labels)}
    for key in ("rebuild", "fold", "exact"):
        refs[key] = refs["keep"]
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
                len(a) == 5 and min(a) > 0 and sum(a) <= b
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

"""DEADWOOD. End-to-end routes, single-signal reads and amendment costs."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns
from typing import NamedTuple

import numpy as np
import rtm_repair_memodaydory_deckbeam as b
import rtm_repair_memodaydory_deckread as dr
import rtm_repair_memodaydory_waterway as water
import torch
from rtm_repair_memodaydory_waterway import cache, cw, ff, fit, j, law, require, sp, ts

SEED = 1541105
SCOPES = ("solo", "dual", "cycle")
MODES = ("full", "compact", "select", "inner", "mlp", "signed")
KEYS = dict(
    zip(MODES, ("full", "compact", "compact", "direct", "mlp", "signed"), strict=True)
)


class Stored(NamedTuple):
    unary: torch.Tensor
    binary: torch.Tensor
    posterior: torch.Tensor
    mass: torch.Tensor | None
    cue: torch.Tensor | None


def settings(file):
    model = json.loads(Path(file).read_bytes())
    return fit.network(SEED), fit.load(model[str(SEED)]), law.g._paths()


def single(x, role, c, paths):
    """Only the selected marker, shared value and edit probes. No hard decode."""
    theta = c["theta"]
    features = theta[:32].reshape(4, 8)
    probes = torch.cat(
        (features[role, None], features[None, 2:].expand(len(x), -1, -1)), dim=1
    )
    tokens = x[:, :-1]
    att = torch.bmm(probes, tokens.transpose(1, 2)).softmax(-1)
    values = (att[:, :1] @ paths[-1]) * att[:, 1:2]
    position = values / values.sum(-1, keepdim=True)
    cues = torch.bmm(torch.cat((position, att[:, 2:]), 1), tokens)
    logits = law.g._bilinear(
        cues[None, :, :1], cues[None, :, 1], theta.expand(len(x), -1)
    )[0, :, 0]
    score = logits.sigmoid() * 2 - 1
    return score.masked_fill(score.abs() <= 1e-12, 0)


def features(x, tools, hist, c, paths):
    read = law.g._read(x[:, :-1].contiguous(), c["theta"].expand(len(x), -1), paths)
    weight = law.posterior(hist)[tools]
    joint = law.mix(c["table"].expand(len(x), -1, -1, -1), read.hard_logits, weight)
    return dr.transport(read.logits, joint), fit.cues(read)


def evaluate(net, c, x, mass, cue, t, mode):
    s = j.direct(mass, t)
    if mode == "inner":
        return s
    key = KEYS[mode]
    w = c[key]
    a = c[key + "Alpha"][ts.group(s, t)]
    used = (~fit.unary(t)) & (a != 0)
    i, m = used.nonzero(as_tuple=True)
    if not i.numel():
        return s
    signed = mass[i] * t[i, m]
    if key == "signed":
        f = w[0] + signed @ w[1:]
    else:
        z = sp.slot(torch.cat((mass[i], signed), 1), w)
        if key == "mlp":
            extra = z.tanh()
        else:
            rows, which = torch.unique_consecutive(i, return_inverse=True)
            prefix = x[rows, :-1] if key == "full" else cue[rows]
            st = ff.stream(net, prefix)
            state = cache.Cache(*(a[which] for a in st))
            extra = cache.finish(net, state, z) - z
        f = sp.value(z, extra, w)
    s[i, m] = ts.mix(s[i, m], f, a[i, m])
    return s


def initial(net, c, paths, data, t, mode, cycle):
    x, tools, hist = data["x"], data["tools"], data["history"]
    if t.size(1) == 2:
        mass, cue = features(x, tools, hist, c, paths)
        return evaluate(net, c, x, mass, cue, t, mode), None
    single_mask = fit.unary(t[:, 0])
    mono = single_mask.nonzero().flatten()
    duo = (~single_mask).nonzero().flatten()
    if mode in ("full", "compact"):
        mass, cue = features(x, tools, hist, c, paths)
        start = evaluate(net, c, x, mass, cue, t, mode)
        if not cycle:
            return start, None
        extra = (mass[mono], cue[mono])
        mass = mass[duo]
    else:
        start = x.new_empty((len(x), 1))
        if len(mono):
            role = (t[mono, 0, 1] > 0).long()
            start[mono, 0] = single(x[mono], role, c, paths)
        if len(duo):
            mass, cue = features(x[duo], tools[duo], hist, c, paths)
            start[duo] = evaluate(net, c, x[duo], mass, cue, t[duo], mode)
        else:
            mass = x.new_empty((0, 4))
        if not cycle:
            return start, None
        extra = (None, None)
    # Preserve both signal marginals, never a future truth value or a second answer.
    posterior = mass[:, 1:3].flip(1) + mass[:, 3:]
    return start, Stored(mono, duo, posterior, *extra)


def revision(net, c, paths, data, t, mode, stored):
    mono, duo, posterior, mass, cue = stored
    x = data["x"]
    result = x.new_empty((len(x), 1))
    if len(duo):
        cols = (t[duo, 0, 1] > 0).long()
        score = posterior.gather(1, cols[:, None]) * 2 - 1
        result[duo] = score.masked_fill(score.abs() <= 1e-12, 0)
    if len(mono):
        if mass is None:
            mass, cue = features(
                x[mono], data["tools"][mono], data["history"], c, paths
            )
        result[mono] = evaluate(net, c, x[mono], mass, cue, t[mono], mode)
    return result


def size(values):
    return sum(t.nbytes for t in values if t is not None)


def answer(net, c, paths, data, scope, mode, trace=None):
    tools = data["tools"]
    demand = slice(None) if scope == "dual" else slice(1, 2)
    flip = dr.orientation(data["refs"][:, demand])
    tab = dr.observe(data["events"][:, demand], flip)
    old, stored = initial(net, c, paths, data, tab[tools], mode, scope == "cycle")
    earlier = old > 0
    if trace is not None:
        trace.append((old, tab))
    del old
    if scope != "cycle":
        return earlier[None]
    # In this workload the correction reverses 11 only, exchanging unary and
    # cancelling tables. This fact is checked against new observations in replay.
    amended = tab.clone()
    amended[:, :, 3:] = dr.observe(data["revision"], flip)
    current = revision(net, c, paths, data, amended[tools], mode, stored)
    later = current > 0
    if trace is not None:
        require(
            torch.equal(fit.unary(amended), ~fit.unary(tab)),
            "Unexpected revision policy",
        )
        first = size((*stored, tab, flip, earlier))
        final = size((tab, amended, earlier, later))
        trace.append((current, amended, first, final))
    return torch.stack((earlier, later, earlier, later))


def generate():
    scenes = law.scene(SEED, 1, ordinary=True)
    history = law.evidence(SEED, 1)
    events = b.pairs(fit.source(SEED, 1))
    other = b.pairs(fit.source(SEED, 1, change=(False, True)))
    require(torch.equal(events["refs"], other["refs"]), "Calibration changed")
    require(
        torch.equal(events["events"][:, :, :3], other["events"][:, :, :3]),
        "Preserved observations changed",
    )
    revision = other["events"][:, 1:, 3:].contiguous()
    return [
        {
            "x": scenes[k].x,
            "tools": scenes[k].tools,
            "history": history[k][:, :4].contiguous(),
            **events,
            "revision": revision,
        }
        for k in law.PANELS
    ]


def schedule():
    for rep in range(3):
        for offset in range(3):
            scope = SCOPES[(offset + rep) % 3]
            for k in range(6):
                yield rep, scope, MODES[(k + 2 * rep + offset) % 6]


def job(model, file, scope, mode):
    net, c, paths = settings(model)
    rows = b.unpack(file)
    model_sum = b.sha(model)
    input_sum = b.digest(b.pack(rows))
    pre = b.peak()
    out = torch.empty(
        b.WARM + b.COUNT,
        4 if scope == "cycle" else 1,
        128,
        2 if scope == "dual" else 1,
        dtype=torch.bool,
    )
    for i in range(b.WARM):
        out[i] = answer(net, c, paths, rows[i], scope, mode)
    ready = b.peak()
    times = []
    start = perf_counter_ns()
    for i in range(b.COUNT):
        begin = perf_counter_ns()
        out[b.WARM + i] = answer(net, c, paths, rows[i % 4], scope, mode)
        times.append(perf_counter_ns() - begin)
    elapsed = perf_counter_ns() - start
    end = b.peak()
    return {
        **b.metrics(elapsed, times, [pre, ready, end]),
        "model": model_sum,
        "input": input_sum,
        "decisions": b.decisions_hash(out),
    }


def measure(model):
    require(sys.platform == "darwin", "Expected ru_maxrss in bytes")
    jobs = []
    with Path(model).open("rb") as handle, tempfile.TemporaryDirectory() as work:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = Path(work) / "held.npz"
        np.savez(file, **b.pack(generate()))
        for rep, scope, mode in schedule():
            raw = subprocess.check_output(
                [sys.executable, __file__, "job", model, str(file), scope, mode]
            )
            jobs.append({"round": rep, "scope": scope, "mode": mode, **json.loads(raw)})
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "macOS": platform.mac_ver()[0],
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "warm": b.WARM,
        "batches": b.COUNT,
        "runs": jobs,
    }


def verify_batch(net, c, paths, data, scope, mode, ref):
    trace = []
    prediction = answer(net, c, paths, data, scope, mode, trace)
    demand = slice(None) if scope == "dual" else slice(1, 2)
    cycle = scope == "cycle"
    errors = []
    expected = []
    labels = []
    for i, x in enumerate(trace):
        score, table = x[:2]
        target, pred, truth = ref[i]
        require(torch.equal(table, target[:, demand]), "Observation reconstruction")
        errors.append(b.compare(score, pred[KEYS[mode]][:, demand]))
        expected.append(pred[KEYS[mode]][:, demand] > 0)
        labels.append(truth[:, demand] > 0)
    if cycle:
        expected *= 2
        labels *= 2
    require(torch.equal(prediction, torch.stack(expected)), "Decision mismatch")
    hits = prediction == torch.stack(labels)
    selected = scope != "dual" and mode not in ("full", "compact")
    one = int(fit.unary(trace[0][1][data["tools"]]).sum()) if selected else 0
    raw = size(data.values())
    return prediction, {
        "maxError": max(errors),
        "hits": int(hits[0].sum()),
        "paired": int(hits[0].all(-1).sum()) if scope == "dual" else None,
        "amendedHits": int(hits[1].sum()) if cycle else None,
        "returned": int(hits.sum()),
        "oneSignal": one,
        "twoSignals": len(data["x"]) - one,
        "rereadOriginal": one if cycle else 0,
        "rawBytes": raw,
        "firstBytes": trace[1][2] if cycle else 0,
        "finalBytes": trace[1][3] if cycle else 0,
    }


def reference(net, c, v, history, original, edited):
    cue, mass = fit.held(v.x, v.tools, history, c)
    ref = []
    for e in (original, edited):
        t = cw.infer(e.measured)
        require(torch.equal(t, e.truth), "Wrong intervention")
        scores, _ = water.score(net, c, v.x, cue, mass, t[v.tools])
        ref.append((t, scores, cw.target(v.forced, t[v.tools])))
    return ref


def check(model, file):
    raw = json.loads(Path(file).read_bytes())
    require(
        (raw["system"], raw["threads"], raw["warm"], raw["batches"])
        == ("Darwin", 1, 2, 24),
        "Run metadata",
    )
    net, c, paths = settings(model)
    rows = generate()
    input_sum = b.digest(b.pack(rows))
    original = fit.source(SEED, 1)
    edited = fit.source(SEED, 1, change=(False, True))
    valid = law.scene(SEED, 1, ordinary=True)
    history = law.evidence(SEED, 1)
    trials = {(s, m): [] for s in SCOPES for m in MODES}
    panels = {}
    for i, k in enumerate(law.PANELS):
        ref = reference(net, c, valid[k], history[k], original, edited)
        panels[k] = {}
        for s in SCOPES:
            panels[k][s] = {}
            for m in MODES:
                pred, panels[k][s][m] = verify_batch(net, c, paths, rows[i], s, m, ref)
                trials[s, m].append(pred)
    expected = {
        key: b.decisions_hash(torch.stack(x[: b.WARM] + x * (b.COUNT // 4)))
        for key, x in trials.items()
    }
    timing = []
    for (rep, s, m), z in zip(schedule(), raw["runs"], strict=True):
        require((rep, s, m) == (z["round"], z["scope"], z["mode"]), "Run order")
        require(
            (z["model"], z["input"], z["decisions"])
            == (b.sha(model), input_sum, expected[s, m]),
            "Hashes",
        )
        row = b.metrics(z["totalNs"], z["batchesNs"], z["rssBytes"])
        require(all(z[k] == val for k, val in row.items()), "Summary mismatch")
        hits = sum(x[s][m]["returned"] for x in panels.values()) * (b.COUNT // 4)
        timing.append(
            {
                "round": rep,
                "scope": s,
                "mode": m,
                "returnedCorrect": hits,
                "nsPerCorrect": z["totalNs"] / hits,
            }
        )
    return {
        "sealed": b.sha(file),
        "verified": len(timing),
        "panels": panels,
        "timing": timing,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        result = {"measure": measure, "job": job, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))

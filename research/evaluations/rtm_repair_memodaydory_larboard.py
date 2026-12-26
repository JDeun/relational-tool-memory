"""LARBOARD. Time an initial plan and a single-tool correction. Score after sealing."""

import fcntl
import json
import math
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_clinker as c
import rtm_repair_memodaydory_deckbeam as b
import rtm_repair_memodaydory_ratline as r
import torch
from rtm_repair_memodaydory_clinker import cw, law, p, w
from rtm_repair_memodaydory_coaster import difference, require
from rtm_repair_memodaydory_ratline import n

SEED = c.SEEDS[-1]
MODES = ("early", "earlyBound", "lateBound", "gate", "gateBound", "direct", "bins")
SCOPES = ("single", "joint")
BITS = 4


def radius(net, theta):
    layer = "model.layers.0.mixer."
    out = net.w[layer + "out_proj.weight"]
    require(layer + "out_proj.bias" not in net.w, "Unexpected output bias")
    vectors = (theta[48:64].view(8, 2).T @ out) * net.w[layer + "norm.weight"]
    groups = vectors.reshape(2, net.c["linear_num_key_heads"], -1)
    return math.sqrt(groups.size(2)) * torch.linalg.vector_norm(groups, dim=2).sum(1)


def setup(model, scope):
    coef = w.fit.load(json.loads(Path(model).read_text())[str(SEED)])
    net = w.fit.network(SEED)
    radii = {key: radius(net, coef[scope + key]) for key in ("early", "late")}
    return net, coef, law.g._paths(), p.first(request(scope)), radii


def request(scope):
    return {"single": (0,), "joint": (0, 1)}[scope]


def schedule():
    for i in range(3):
        for j in range(2):
            for k in range(len(MODES)):
                yield i, SCOPES[(i + j) % 2], MODES[(k + 2 * i + j) % len(MODES)]


def dataset(scope):
    env = p.world(SEED, 1)
    rows = []
    for v in c.scenes(SEED, 1, env).values():
        for rho in (0, 1):
            log, replies = p.observe(env, request(scope), rho)
            rows.append(
                {
                    "x": v.x[:, :19].contiguous(),
                    "tools": v.tools,
                    "s": log.s,
                    "c": log.c,
                    "rho": torch.tensor([rho]),
                    "signals": replies,
                }
            )
    return rows


def evidence(data):
    return p.Log(data["s"], data["c"], int(data["rho"].item()))


def summarize(log):
    pi, prob = p.filter_log(log)
    if not log.rho:
        return pi[:, :3], prob[:, :3]
    return pi, prob


def flags(mask):
    return (mask.view(-1, 8).long() << torch.arange(8)).sum(1).to(torch.uint8)


def expand(packed):
    return ((packed[:, None].long() >> torch.arange(8)) & 1).bool().flatten()


def certify(raw, r0, theta, alpha, bound):
    mid = raw + r0 @ theta[32:48].view(8, 2) + theta[64:]
    baseline = raw.sigmoid()
    low = torch.lerp(baseline, (mid - bound).sigmoid(), alpha) - 1e-9
    high = torch.lerp(baseline, (mid + bound).sigmoid(), alpha) + 1e-9
    code = c.encode(low, BITS)
    return code, code == c.encode(high, BITS)


def variable(fit, scope, mode):
    key = mode.removesuffix("Bound")
    return key not in ("direct", "bins") and bool(fit[1][scope + key + "4Alpha"] != 0)


def encode(fit, x, tools, pi, scope, mode):
    net, coef, paths, table, radii = fit
    key = mode.removesuffix("Bound")
    read = law.g._read(x, coef["theta"].expand(len(x), -1), paths)
    if mode != "bins" and not variable(fit, scope, mode):
        return c.encode(read.logits.sigmoid(), BITS), None, 0
    f = law.mix(
        coef["table"].expand(len(x), -1, -1, -1), read.hard_logits, x.new_zeros(len(x))
    )
    if mode == "bins":
        _, v, u, t = f.unbind(1)
        return c.encode(torch.stack([u + t, v + t], 1), BITS), None, 0
    q = cw.probabilities(read.logits)
    r0 = torch.cat([q, f - q], 1)
    tag = scope + key
    theta = coef[tag]
    alpha = coef[tag + "4Alpha"]
    stable = None
    if mode.endswith("Bound"):
        limit = (
            r0.abs() @ theta[48:64].view(8, 2).abs() if key == "gate" else radii[key]
        )
        code, stable = certify(read.logits, r0, theta, alpha, limit)
        take = (~stable).nonzero().flatten()
        if not len(take):
            return code, stable, 0
    else:
        code = torch.empty(len(x), dtype=torch.uint8)
        take = slice(None)
    r1 = r0[take]
    z = c.sp.slot(c.relation(pi[:, 0], table), theta)[tools[take]]
    if key == "gate":
        extra = z.tanh() * r1
    else:
        cues = w.fit.cues(read)[take]
        seq = torch.cat([c.layout(cues, z, key), r1[:, None]], 1)
        extra = net.layer(seq, 0)[:, -1] - r1
    logits = read.logits[take]
    adjusted = (
        logits
        + r1 @ theta[32:48].view(8, 2)
        + extra @ theta[48:64].view(8, 2)
        + theta[64:]
    )
    code[take] = c.encode(torch.lerp(logits.sigmoid(), adjusted.sigmoid(), alpha), BITS)
    return code, stable, len(r1)


def reply(fit, scope, packet, ids, pi, prob, signals):
    matrix = c.matrix(pi, fit[3])
    code = r.unpack(packet, BITS)
    y = c.outcomes(c.masses(c.pair(code, BITS)), matrix[ids])
    plan = n.plan(y, prob[ids], "single" if scope == "single" else "balanced")
    return torch.stack([code.long(), plan.pick, n.select(plan, signals[ids])])


def first(fit, data, scope, mode):
    pi, prob = summarize(evidence(data))
    ids = data["tools"]
    code, stable, work = encode(fit, data["x"], ids, pi, scope, mode)
    packet = r.pack(code, BITS)
    saved = None if stable is None else flags(stable)
    result = reply(fit, scope, packet, ids, pi, prob, data["signals"])
    return result, packet, saved, work


def correction(fit, data, scope, mode, packet, saved):
    original = evidence(data)
    s = original.s[:1].clone()
    s[0, 1, 0] ^= 1
    pi, prob = summarize(p.Log(s, original.c[:1], original.rho))
    rows = (data["tools"] == 0).nonzero().flatten()
    code = r.unpack(packet, BITS)[rows]
    ids = data["tools"][rows]
    count = work = 0
    if variable(fit, scope, mode):
        take = (
            torch.arange(len(rows))
            if saved is None
            else (~expand(saved)[rows]).nonzero().flatten()
        )
        count = len(take)
        if count:
            code[take], _, work = encode(
                fit, data["x"][rows[take]], ids[take], pi, scope, mode
            )
    result = reply(fit, scope, r.pack(code, BITS), ids, pi, prob, data["signals"][:1])
    return result, count, work


def cycle(fit, data, scope, mode, log=None):
    start = perf_counter_ns()
    a, packet, saved, _ = first(fit, data, scope, mode)
    mid = perf_counter_ns()
    b1, _, _ = correction(fit, data, scope, mode, packet, saved)
    end = perf_counter_ns()
    if log is not None:
        log.append((mid - start, end - mid))
    return torch.cat([a, b1], 1)


def job(model, file, scope, mode):
    fit = setup(model, scope)
    rows = b.unpack(file)
    model_sum = b.sha(model)
    input_sum = b.digest(b.pack(rows))
    require(rows[0]["s"].size(2) == len(request(scope)), "Scope")
    pre = b.peak()
    out = torch.empty(b.WARM + b.COUNT, 3, 144, dtype=torch.long)
    for i in range(b.WARM):
        out[i] = cycle(fit, rows[i], scope, mode)
    ready = b.peak()
    times, log = [], []
    start = perf_counter_ns()
    for i in range(b.COUNT):
        t = perf_counter_ns()
        out[b.WARM + i] = cycle(fit, rows[i % 4], scope, mode, log)
        times.append(perf_counter_ns() - t)
    elapsed = perf_counter_ns() - start
    end = b.peak()
    return {
        **b.metrics(elapsed, times, [pre, ready, end]),
        "model": model_sum,
        "input": input_sum,
        "decisions": b.decisions_hash(out),
        "parts": log,
    }


def measure(model):
    require(sys.platform == "darwin", "Expected ru_maxrss in bytes")
    jobs = []
    with Path(model).open("rb") as handle, tempfile.TemporaryDirectory() as work:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for scope in SCOPES:
            np.savez(Path(work) / (scope + ".npz"), **b.pack(dataset(scope)))
        for rep, scope, mode in schedule():
            raw = subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "job",
                    model,
                    str(Path(work) / (scope + ".npz")),
                    scope,
                    mode,
                ]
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


def reference(fit, data, scope, log):
    """No branch merging, certificates or stored answer use, all 128 rows."""
    net, coef, paths, table, _ = fit
    x = data["x"]
    tools = data["tools"]
    pi, prob = p.filter_log(log)
    read = law.g._read(x, coef["theta"].expand(len(x), -1), paths)
    f = law.mix(
        coef["table"].expand(len(x), -1, -1, -1), read.hard_logits, x.new_zeros(len(x))
    )
    q = cw.probabilities(read.logits)
    raw = torch.cat([q, f - q], 1)
    d = c.Features(
        read.logits,
        raw,
        w.fit.cues(read),
        torch.zeros_like(raw),
        c.relation(pi[:, 0], table)[tools],
    )
    codes = {
        "direct": c.encode(d.logits.sigmoid(), BITS),
        "bins": c.encode(torch.stack([f[:, 2] + f[:, 3], f[:, 1] + f[:, 3]], 1), BITS),
    }
    for key in ("early", "late", "gate"):
        tag = scope + key
        codes[key] = r.quantize(d, c.predict(net, d, coef[tag], key), coef, tag, BITS)
    actual = c.matrix(pi, table)
    ref = r.explicit(pi, table)
    error = difference(actual, ref)
    require(error < 1e-9, "Linear reduction")
    out = {}
    for key, code in codes.items():
        y = c.outcomes(c.masses(c.pair(code, BITS)), ref[tools])
        policy = n.plan(y, prob[tools], "single" if scope == "single" else "balanced")
        out[key] = torch.stack(
            [code.long(), policy.pick, n.select(policy, data["signals"][tools])]
        )
    return out, error


def replay(model, scope):
    fit = setup(model, scope)
    rows = dataset(scope)
    digest = b.digest(b.pack(rows))
    env = p.world(SEED, 1)
    scenes = list(c.scenes(SEED, 1, env).values())
    decisions = {k: [] for k in MODES}
    panels = []
    markers = {}
    err = 0.0
    objective = "single" if scope == "single" else "balanced"
    for i, data in enumerate(rows):
        ids = data["tools"]
        changed = ids == 0
        log = evidence(data)
        alt = n.amend(log, 0, request(scope))
        previous, e = reference(fit, data, scope, log)
        revised, f = reference(fit, data, scope, alt)
        err = max(err, e, f)
        y = p.target(env, scenes[i // 2], request(scope))
        stats = {}
        for mode in MODES:
            key = mode.removesuffix("Bound")
            a, packet, saved, work = first(fit, data, scope, mode)
            z, reads, again = correction(fit, data, scope, mode, packet, saved)
            require(torch.equal(a, previous[key]), "Initial code/probe/answer")
            require(
                torch.equal(z, revised[key][:, changed]), "Corrected code/probe/answer"
            )
            require(
                torch.equal(a[:, ~changed], revised[key][:, ~changed]), "Unrelated rows"
            )
            combined = torch.cat([a, z], 1)
            decisions[mode].append(combined)
            ok = n.correct(combined[2], torch.cat([y, y[changed]]), objective)
            saved_size = packet.numel() + (0 if saved is None else saved.numel())
            markers[mode] = saved_size
            stats[mode] = {
                **n.score(ok, combined[1], objective),
                "originalHits": int(ok[:128].sum()),
                "correctedHits": int(ok[128:].sum()),
                "originalPairs": int(ok[:128].all(1).sum()),
                "correctedPairs": int(ok[128:].all(1).sum()),
                "originalChecks": int((a[1] > 0).sum()),
                "correctedChecks": int((z[1] > 0).sum()),
                "initialWork": work,
                "updateWork": again,
                "updateRowsRead": reads,
                "tokens": 19 * (128 + reads),
                "stored": saved_size,
                "changedCode": int((a[0, changed] != z[0]).sum()),
                "changedAnswer": int((a[2, changed] != z[2]).sum()),
            }
        panels.append(stats)
    totals = {k: n.co.add([panel[k] for panel in panels]) for k in MODES}
    for k in MODES:
        require(totals[k].pop("stored") == 4 * markers[k], "Storage changed")
        totals[k]["bytesPerBatch"] = markers[k]
    hashes = {
        k: b.decisions_hash(torch.stack(x[: b.WARM] + x * (b.COUNT // 4)))
        for k, x in decisions.items()
    }
    return {
        "input": digest,
        "hashes": hashes,
        "maxError": err,
        "totals": totals,
        "panels": panels,
        "mixtures": {
            k: float(fit[1][scope + k + "4Alpha"]) for k in ("early", "late", "gate")
        },
    }


def check(model, file):
    raw = json.loads(Path(file).read_text())
    require(
        (raw["system"], raw["warm"], raw["batches"], raw["threads"])
        == ("Darwin", 2, 24, 1),
        "Environment",
    )
    ref = {s: replay(model, s) for s in SCOPES}
    digest = b.sha(model)
    items = []
    for (rep, s, k), row in zip(schedule(), raw["runs"], strict=True):
        require((row["round"], row["scope"], row["mode"]) == (rep, s, k), "Order")
        require(
            (row["model"], row["input"], row["decisions"])
            == (digest, ref[s]["input"], ref[s]["hashes"][k]),
            "Hash",
        )
        metrics = b.metrics(row["totalNs"], row["batchesNs"], row["rssBytes"])
        require(all(row[i] == v for i, v in metrics.items()), "Metric")
        for times, elapsed in zip(row["parts"], row["batchesNs"], strict=True):
            require(min(times) > 0 and sum(times) <= elapsed, "Intervals")
        initial, update = map(sum, zip(*row["parts"], strict=True))
        totals = ref[s]["totals"][k]
        items.append(
            {
                "round": rep,
                "scope": s,
                "mode": k,
                "updateNs": update,
                "initialNs": initial,
                "perCorrectNs": row["totalNs"] / (6 * totals["hits"]),
                "perCompleteNs": row["totalNs"] / (6 * totals["pairs"]),
                **{
                    x: row[x]
                    for x in ("totalNs", "medianNs", "p95Ns", "peakBytes", "addedBytes")
                },
            }
        )
    return {
        "sealed": b.sha(file),
        "verified": len(items),
        "timing": items,
        "reference": ref,
        "initialTokensPerBatch": 128 * 19,
        "scheduledRows": 128 * b.COUNT,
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

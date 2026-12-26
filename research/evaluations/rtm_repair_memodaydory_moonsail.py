"""MOONSAIL. Time immutable branch tables, then independently score sealed hashes."""

import fcntl
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import rtm_repair_memodaydory_bosun as b
import rtm_repair_memodaydory_deckbeam as beam
import torch
from rtm_repair_memodaydory_bosun import c, n, require, u, w

SEED = u.SEEDS[-1]
METHODS = ("rows", "table", "tri", "gate", "sign", "freqMinimum")
REQUEST = {"single": (0,), "joint": (0, 1)}


def setup(path):
    coef = w.fit.load(json.loads(Path(path).read_bytes())[str(SEED)])
    return w.fit.network(SEED), coef, c.law.g._paths()


def brief(log, v, y, modes):
    s = log.s.clone()
    if modes == (0,):
        s[:, :, 1] = 0
    return {
        "x": v.x[:, :19].contiguous(),
        "ids": v.tools,
        "s": s,
        "c": log.c,
        "z": log.context,
        "signals": y.audit,
    }


def schedule():
    for i in range(3):
        for j in range(2):
            scope = ("single", "joint")[(i + j) % 2]
            for k in range(len(METHODS)):
                yield i, scope, METHODS[(k + 2 * i + j) % len(METHODS)]


def evidence(data):
    return u.Record(data["c"], data["s"], data["z"])


def amend(log):
    c0 = log.c[:1].clone()
    c0[0, 1] ^= 1
    return u.Record(c0, log.s[:1], log.context[:1])


def encode(fit, x, ids, bank, scope, method):
    net, coef, paths = fit
    raw = c.law.g._read(x, coef["theta"].expand(len(x), -1), paths)
    if method == "sign":
        return c.cw.probabilities(raw.logits).argmax(-1)
    bins = c.law.mix(
        coef["table"].expand(len(x), -1, -1, -1), raw.hard_logits, x.new_zeros(len(x))
    )
    if method == "freqMinimum":
        return b.low_risk(bins, bank, ids)
    soft = c.cw.probabilities(raw.logits)
    read = torch.cat([soft, bins - soft], 1)
    cues = w.fit.cues(raw) if method != "gate" else None
    d = u.feature((raw.logits, read, cues, None), bank, REQUEST[scope], ids)
    key = "gate" if method == "gate" else "early"
    return u.scores(net, d, coef[scope + key], key, explicit=method == "tri").argmax(1)


def decisions(bank, modes, code, ids, by_row):
    # Eight uint8 values per policy: action index and seven branch replies.
    if by_row:
        forecast = u.score_grid(bank)[ids, code]
        prob = bank.prob[ids]
    else:
        forecast = u.score_grid(bank).flatten(0, 1)
        prob = bank.prob.repeat_interleave(4, dim=0)
    chosen = n.plan(forecast, prob, "single" if len(modes) == 1 else "balanced")
    buf = torch.cat([chosen.pick[:, None], chosen.action], dim=1).to(torch.uint8)
    return buf if by_row else buf[ids * 4 + code]


def reply(bank, modes, packet, ids, signals, by_row):
    code = b.unpack(packet)
    result = decisions(bank, modes, code, ids, by_row).long()
    choice = result[:, 0]
    # The only lookup of a received signal is the selected time, or sentinel.
    padded = torch.nn.functional.pad(signals, (1, 0))
    selected = padded[ids, choice]
    col = (2 * choice - 1).clamp_min(0) + selected
    return torch.stack(
        [code, result[:, 1], choice, result[:, 1:].gather(1, col[:, None]).flatten()]
    )


def cycle(fit, data, scope, method, log=None):
    modes = REQUEST[scope]
    rate = fit[1]["rate"]
    t = perf_counter_ns()
    base = evidence(data)
    bank = u.bank(base, rate, modes)
    ids = data["ids"]
    packed = b.pack(encode(fit, data["x"], ids, bank, scope, method))
    old = reply(bank, modes, packed, ids, data["signals"], method == "rows")
    mid = perf_counter_ns()
    bank = u.bank(amend(base), rate, modes)
    mask = ids == 0
    part = ids[mask]
    if method == "sign":
        revised = b.pack(b.unpack(packed)[mask])
    else:
        revised = b.pack(encode(fit, data["x"][mask], part, bank, scope, method))
    new = reply(bank, modes, revised, part, data["signals"][:1], method == "rows")
    stop = perf_counter_ns()
    if log is not None:
        log.append((mid - t, stop - mid))
    return torch.cat([old, new], dim=1)


def job(model, source, scope, method):
    fit = setup(model)
    rows = beam.unpack(source)
    hashes = {
        "model": beam.sha(model),
        "input": beam.digest(beam.pack(rows)),
        "implementation": beam.sha(__file__),
    }
    pre = beam.peak()
    out = torch.empty(beam.WARM + beam.COUNT, 4, 144, dtype=torch.long)
    for i in range(beam.WARM):
        out[i] = cycle(fit, rows[i], scope, method)
    ready = beam.peak()
    times, parts = [], []
    now = perf_counter_ns()
    for i in range(beam.COUNT):
        start = perf_counter_ns()
        out[beam.WARM + i] = cycle(fit, rows[i % 4], scope, method, parts)
        times.append(perf_counter_ns() - start)
    elapsed = perf_counter_ns() - now
    peak = beam.peak()
    return {
        **hashes,
        **beam.metrics(elapsed, times, [pre, ready, peak]),
        "decisions": beam.decisions_hash(out),
        "parts": parts,
    }


def measure(model):
    require(sys.platform == "darwin" and beam.WARM == 2 and beam.COUNT == 24, "Host")
    jobs = []
    with Path(model).open("rb") as guard, tempfile.TemporaryDirectory() as work:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for scope, modes in REQUEST.items():
            rows = [brief(z, v, y, modes) for _, _, v, z, y in u.source(SEED, 20, 2)]
            np.savez(Path(work) / (scope + ".npz"), **beam.pack(rows))
        for rep, scope, method in schedule():
            raw = subprocess.check_output(
                [
                    sys.executable,
                    __file__,
                    "job",
                    model,
                    str(Path(work) / (scope + ".npz")),
                    scope,
                    method,
                ]
            )
            jobs.append(
                {"round": rep, "scope": scope, "method": method, **json.loads(raw)}
            )
    return {
        "system": platform.system(),
        "cpu": platform.machine(),
        "python": platform.python_version(),
        "os": platform.mac_ver()[0],
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "threads": torch.get_num_threads(),
        "warm": beam.WARM,
        "batches": beam.COUNT,
        "runs": jobs,
    }


def reference(fit, v, log, y, modes, revised=False):
    # Separate dense evaluation. Recompute all codes, even the history-free one.
    net, coef, _ = fit
    if revised:
        changed = log.c.clone()
        changed[0, 1] ^= 1
        log = log._replace(c=changed)
    bank = u.bank(log, coef["rate"], modes)
    raw = c.features(net, v.x, coef)
    d = u.feature(raw, bank, modes, v.tools)
    codes = b.all_codes(net, coef, d, bank, modes, v.tools)
    keep = v.tools == 0 if revised else v.tools >= 0
    answers = {}
    for method in METHODS:
        key = {"rows": "early", "table": "early", "tri": "exact"}.get(method, method)
        result = b.decode(bank, v.tools, codes[key])
        policy = b.plan(result, modes)
        selected = n.select(policy, y.audit[v.tools])
        decisions = torch.stack(
            (result.code, policy.action[:, 0], policy.pick, selected)
        )
        answers[method] = decisions[:, keep]
    truth = b.label(v, y, modes)
    return answers, truth[keep]


def assess(out, actual, modes):
    conflict = out[:, [1, 3]] ^ actual[:, None]
    hits = len(modes) - (conflict & 1) - (conflict >> 1)
    return {
        "hits": hits.sum((0, 2)).tolist(),
        "pairs": (conflict == 0).sum((0, 2)).tolist(),
        "actions": out[:, 2].reshape(-1).bincount(minlength=4).tolist(),
    }


def replay(model, scope):
    fit = setup(model)
    modes = REQUEST[scope]
    rows, first, last = [], [], []
    for _, _, v, log, y in u.source(SEED, 20, 2):
        rows.append(brief(log, v, y, modes))
        first.append(reference(fit, v, log, y, modes))
        last.append(reference(fit, v, log, y, modes, True))
    hashes = {}
    results = {}
    for method in METHODS:
        parts = []
        result = {}
        for field, data in [("initial", first), ("edit", last)]:
            out = torch.stack([item[0][method] for item in data])
            result[field] = assess(out, torch.stack([item[1] for item in data]), modes)
            parts.append(out)
        full = torch.cat(parts, dim=2)
        order = [0, 1] + [i % 4 for i in range(beam.COUNT)]
        hashes[method] = beam.decisions_hash(full[order])
        result["packetBytes"] = [32, 4]
        result["branchBytes"] = [1024, 128] if method == "rows" else [256, 32]
        result["inputPositions"] = [128 * 19, 0 if method == "sign" else 16 * 19]
        results[method] = result
    require(hashes["rows"] == hashes["table"] == hashes["tri"], "Expansion")
    return {"totals": results, "hashes": hashes, "input": beam.digest(beam.pack(rows))}


def check(model, file):
    sealed = json.loads(Path(file).read_text())
    require(
        (sealed["threads"], sealed["warm"], sealed["batches"]) == (1, 2, 24), "Runtime"
    )
    reference_data = {scope: replay(model, scope) for scope in REQUEST}
    stats = []
    for (i, scope, method), row in zip(schedule(), sealed["runs"], strict=True):
        require(
            (i, scope, method) == (row["round"], row["scope"], row["method"]), "Order"
        )
        ref = reference_data[scope]
        require(
            (row["implementation"], row["model"], row["input"], row["decisions"])
            == (
                beam.sha(__file__),
                beam.sha(model),
                ref["input"],
                ref["hashes"][method],
            ),
            "Digest",
        )
        metrics = beam.metrics(row["totalNs"], row["batchesNs"], row["rssBytes"])
        require(all(row[k] == v for k, v in metrics.items()), "Metrics")
        for pair, duration in zip(row["parts"], row["batchesNs"], strict=True):
            require(min(pair) > 0 and sum(pair) <= duration, "Cycle")
        pre, edit = map(sum, zip(*row["parts"], strict=True))
        r = ref["totals"][method]
        correct = 6 * (r["initial"]["hits"][1] + r["edit"]["hits"][1])
        stats.append(
            {
                "initialNs": pre,
                "updateNs": edit,
                "perCorrectNs": row["totalNs"] / correct,
                **{
                    k: row[k]
                    for k in (
                        "round",
                        "scope",
                        "method",
                        "totalNs",
                        "medianNs",
                        "p95Ns",
                        "peakBytes",
                        "addedBytes",
                    )
                },
            }
        )
    t = {(s["scope"], s["method"], s["round"]): s["totalNs"] for s in stats}
    faster = all(
        t[scope, "table", i] < t[scope, "rows", i]
        for scope in REQUEST
        for i in range(3)
    )
    return {
        "sealed": beam.sha(file),
        "verified": len(stats),
        "reference": reference_data,
        "timing": stats,
        "tableAlwaysFaster": faster,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():
        payload = {"measure": measure, "job": job, "check": check}[sys.argv[1]](
            *sys.argv[2:]
        )
    print(json.dumps(payload, allow_nan=False, sort_keys=True, indent=2))

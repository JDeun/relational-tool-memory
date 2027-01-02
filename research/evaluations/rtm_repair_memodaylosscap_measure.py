"""R9185. Limit expected action loss before skipping a live verification."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydemand_data as demand
import rtm_repair_memodayninth_data as ninth
import rtm_repair_memodayquerysign_data as source
import rtm_repair_memodayresidualsign_data as fresh  # noqa: F401
from rtm_prefix_locks import PINS
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodaydemandcost_measure import build as fixed
from rtm_repair_memodayreadcost_measure import compile_policy, run
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_route import discover
from rtm_repair_memodaywal_service import Service

REG = "fb209fb5e875e84606aa5ef5ba748fd49f459af3"
NAMES = ("measure", "score", "verify")
ARMS = ("stop", "weighted", "selective", "capped")


def file(n, label):
    if n not in range(9185, 9188) or label != NAMES[n - 9185]:
        raise ValueError("Unknown capped inspection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaylosscap-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9185]), PINS[n])


def schedule():
    rng = np.random.default_rng(918504)
    seq = np.empty((64, 4, 64, 4), np.int8)
    for i, r, b in np.ndindex(64, 4, 16):
        base = rng.permutation(4)
        for j in range(4):
            seq[i, r, 4 * b + j] = np.roll(base, j)
    return seq


def limit(values, mass):
    """Never split tied prefix risks or look at observations from the future."""
    if (
        mass.shape != values.shape
        or values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or not np.isfinite(mass).all()
        or values.min() < -1e-10
        or mass.min() < 0
        or abs(mass.sum() - 1) > 1e-10
    ):
        raise ValueError("Expected plausible prefix masses and information gains")
    levels, group = np.unique(np.round(values, 12), return_inverse=True)
    payment = mass * 16 * np.maximum(0, values)
    cumulative = np.cumsum(np.bincount(group, weights=payment))
    skip = ((levels <= 0.5) & (cumulative <= 1))[group]
    return skip, payment[skip].sum(), mass[skip].sum()


def build(table, plan, gain, weight, arm):
    if arm in (0, 1, 2):
        compiled, ranks = fixed(table, plan, gain, weight, (0, 1, 3)[arm])
        return compiled, ranks, None, None
    if arm != 3:
        raise ValueError("Unknown strategy")
    raw = gain @ weight
    rounded = np.round(raw, 12)
    np.put_along_axis(rounded, table["ranks"], -np.inf, axis=1)
    ranks = rounded.argmax(1)
    best = raw[np.arange(len(ranks)), ranks]
    skip, loss, probability = limit(best, table["likelihood"].mean(axis=1))
    ranks[skip] = -1
    options = {
        "choice": np.broadcast_to(ranks[:, None], (256, 4)),
        "after": plan["after"],
    }
    return compile_policy(table, options, 2), ranks, loss, probability


def measure(table, plan, gain, bank):
    seq = schedule()
    obs = {k: np.empty(seq.shape, dtype=np.int64) for k in ("wall", "cpu", "counts")}
    obs["sequence"] = seq
    obs["bound"] = np.empty(64)
    obs["skip"] = np.empty(64)
    for k in ("sites", "bits"):
        obs[k] = np.full((*seq.shape, 9), -1, dtype=np.int8)
    obs["decision"] = np.empty((*seq.shape, 32), np.uint8)
    obs["choice"] = np.empty((64, 256, 4), np.int8)
    worlds = [world(9185000 + i) for i in range(64)]
    obs["change"] = np.stack([c for _, c in worlds])
    obs["order"] = np.stack([discover(h) for h, _ in worlds])
    obs["weight"] = np.ones((64, 32), int)
    obs["build"] = np.empty((64, 4), np.int64)
    obs["storage"] = np.empty((64, 4), np.int64)
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    with Service(bank["left"][0, ::2], past) as db:
        for i, order in enumerate(obs["order"]):
            heavy = np.random.default_rng([918503, i]).permutation(32)[:4]
            obs["weight"][i, heavy] = 9
            ranked = obs["weight"][i, order] / 2
            policies = []
            for arm in range(4):
                begin = perf_counter_ns()
                compiled, choice, bound, skip = build(table, plan, gain, ranked, arm)
                obs["build"][i, arm] = perf_counter_ns() - begin
                if arm == 3:
                    obs["bound"][i], obs["skip"][i] = bound, skip
                obs["choice"][i, :, arm] = choice
                obs["storage"][i, arm] = sum(x.nbytes for x in compiled)
                policies.append(compiled)
            if i == 0:
                for idx in range(16):
                    db.stage(obs["change"][0, 0, idx])
                    for compiled in policies:
                        run(db, order, past, compiled)
            for r, j in np.ndindex(4, 64):
                db.stage(obs["change"][i, r, j])
                for arm in seq[i, r, j].tolist():
                    key = i, r, j, arm
                    policy = policies[arm]
                    c, w = process_time_ns(), perf_counter_ns()
                    answer, trace, replies = run(db, order, past, policy)
                    v, t = perf_counter_ns(), process_time_ns()
                    obs["wall"][key] = v - w
                    obs["cpu"][key] = t - c
                    obs["decision"][key] = answer
                    obs["counts"][key] = len(trace)
                    obs["sites"][key][: len(trace)] = trace
                    obs["bits"][key][: len(trace)] = replies
    return obs


def main(dest):
    out = dest / file(9185, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    result = measure(
        ninth.table.read(9128),
        ninth.read(9134),
        demand.read(9162)["gain"],
        source.read(9155),
    )
    io.save(
        out,
        {
            "run": 9185,
            "registration": REG,
            "sources": [PINS[k] for k in (9128, 9134, 9155, 9162)],
            "seeds": [9185000, 918503, 918504],
            "arms": ARMS,
            "regimes": ninth.table.REGIMES,
            "warmups": 16,
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version,
            "layout": "New histories, regimes, maps, methods. Bound is the ex ante loss limit used across skipped transcripts, skip the corresponding prefix probability. Independent live WAL reads. Per-request wall and process CPU duration ns. Eight or nine visits with -1 padding. Ninth rank by history, code and arm (-1 stops). Decision table compilation ns and retained dispatch bytes. Excludes publication, training, history discovery, the initial probability tables and model inference.",
        },
        result,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)

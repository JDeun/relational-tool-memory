"""R9214. Observe changed sources in SQLite and bound optional action loss."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayspancap_data as d
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodaybundle_measure import authorized, run
from rtm_repair_memodayreadcost_measure import compile_policy
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service


def schedule():
    seq = np.empty((64, 256, 5), np.int8)
    rng = np.random.default_rng(921404)
    for i in range(64):
        for j in range(0, 256, 5):
            base = rng.permutation(5)
            for offset in range(min(5, 256 - j)):
                seq[i, j + offset] = np.roll(base, offset)
    return seq.reshape(64, 4, 64, 5)


def omissions(bound, mass, allowed):
    if (
        bound.shape != mass.shape
        or allowed.shape != mass.shape
        or mass.ndim != 1
        or not np.isfinite(mass).all()
        or np.any(mass < 0)
        or abs(mass.sum() - 1) > 1e-10
        or not np.isfinite(bound).all()
        or np.any(bound < -1e-9)
    ):
        raise ValueError("Invalid evidence budget")
    eligible = np.flatnonzero(allowed)
    _, index = np.unique(np.round(bound[eligible], 12), return_inverse=True)
    cost = mass * np.maximum(0, bound)
    cumulative = np.cumsum(np.bincount(index, weights=cost[eligible]))
    omit = np.zeros(len(mass), bool)
    omit[eligible] = cumulative[index] <= 1
    return omit, cost[omit].sum(), mass[omit].sum()


def build(table, plan, gain, weight, limits, arm):
    if arm not in range(5):
        raise ValueError("Unknown inspection policy")
    if arm == 0:
        return (
            (*compile_policy(table, plan, 0), np.full(64, -1, np.int8)),
            np.full(256, -1, np.int8),
            None,
            None,
        )
    raw = gain @ weight
    scores = np.round(raw, 12)
    np.put_along_axis(scores, table["ranks"], -np.inf, axis=1)
    choice = scores.argmax(1)
    bundle = authorized(choice)
    cost = prob = None
    if arm >= 2:
        idx = np.arange(256)
        eligible = np.repeat(bundle < 0, 4) & (raw[idx, choice] <= 0.5)
        cap = np.full(32, 16) if arm == 2 else limits[arm - 3]
        bound = gain[idx, choice] @ (weight * cap)
        omit, cost, prob = omissions(bound, table["likelihood"].mean(1), eligible)
        choice[omit] = -1
    options = {
        "choice": np.broadcast_to(choice[:, None], (256, 4)),
        "after": plan["after"],
    }
    return (*compile_policy(table, options, 2), bundle), choice, cost, prob


def measure(public, table, plan, gain, bank):
    sequence = schedule()
    raw = {
        key: np.empty(sequence.shape, np.int64)
        for key in ("wall", "cpu", "counts", "calls")
    }
    raw["sequence"] = sequence
    for name in ("bits", "sites"):
        raw[name] = np.full((*sequence.shape, 9), -1, np.int8)
    raw["decision"] = np.empty((*sequence.shape, 32), np.uint8)
    raw["choice"] = np.empty((64, 256, 5), np.int8)
    raw["bundle"] = np.empty((64, 64, 5), np.int8)
    for key in ("skip", "bound"):
        raw[key] = np.empty((64, 3))
    for key in ("build", "storage"):
        raw[key] = np.empty((64, 5), np.int64)
    raw["order"], raw["weight"] = public["order"], public["weight"]
    raw["change"] = np.empty((64, 4, 64, 32), np.int8)
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    with Service(bank["left"][0, ::2], past) as db:
        for i, order in enumerate(raw["order"]):
            weight = raw["weight"][i, order] / 2
            limits = public["limit"][:, order]
            policies = []
            for arm in range(5):
                start = perf_counter_ns()
                compiled, ranks, bound, prob = build(
                    table, plan, gain, weight, limits, arm
                )
                raw["build"][i, arm] = perf_counter_ns() - start
                raw["storage"][i, arm] = sum(t.nbytes for t in compiled)
                raw["choice"][i, :, arm] = ranks
                raw["bundle"][i, :, arm] = compiled[-1]
                if arm >= 2:
                    raw["bound"][i, arm - 2] = bound
                    raw["skip"][i, arm - 2] = prob
                policies.append(compiled)
            history, changes = world(9214000 + i)
            np.testing.assert_array_equal(history, public["history"][i])
            raw["change"][i] = changes
            if i == 0:
                for change in changes[0, :16]:
                    db.stage(change)
                    for policy in policies:
                        run(db, order, past, policy)
            for regime, j in np.ndindex(4, 64):
                db.stage(changes[regime, j])
                for arm in sequence[i, regime, j].tolist():
                    key = i, regime, j, arm
                    compiled = policies[arm]
                    c, w = process_time_ns(), perf_counter_ns()
                    result, sites, bits, calls = run(db, order, past, compiled)
                    end, cpu = perf_counter_ns(), process_time_ns()
                    raw["wall"][key] = end - w
                    raw["cpu"][key] = cpu - c
                    raw["calls"][key] = calls
                    raw["counts"][key] = len(sites)
                    raw["sites"][key][: len(sites)] = sites
                    raw["bits"][key][: len(bits)] = bits
                    raw["decision"][key] = result
    return raw


def main(dest):
    out = dest / d.file(9214, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = measure(
        d.read(9213),
        d.b.ninth.table.read(9128),
        d.b.ninth.read(9134),
        d.b.demand.read(9162)["gain"],
        d.span.read(9206),
    )
    d.io.save(
        out,
        {
            "run": 9214,
            "registration": d.REG,
            "sources": [d.PINS[n] for n in (9128, 9134, 9162, 9206, 9213)],
            "arms": d.ARMS,
            "seed": 921404,
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "warmups": 16,
            "layout": "Live SQL probes from five policies on each map. Build/wall/cpu in nanoseconds. Bound and omitted probability mass by history and cap. Clocks exclude database staging, construction of lookup tables and both potential model readouts.",
        },
        obs,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else d.io.ROOT)

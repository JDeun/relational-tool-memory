"""R9189. Preauthorize only queries needed after all four possible answers."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaybundle_data as d
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodaylosscap_measure import limit
from rtm_repair_memodayreadcost_measure import compile_policy
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service


def schedule():
    rng = np.random.default_rng(918904)
    seq = np.empty((64, 256, 5), np.int8)
    for i in range(64):
        for j in range(0, 256, 5):
            base = rng.permutation(5)
            for offset in range(min(5, 256 - j)):
                seq[i, j + offset] = np.roll(base, offset)
    return seq.reshape(64, 4, 64, 5)


def authorized(ranks):
    if ranks.shape != (256,) or not ((ranks >= -1) & (ranks < 32)).all():
        raise ValueError("Bad ninth ranks")
    rows = ranks.reshape(64, 4)
    return np.where((rows == rows[:, :1]).all(1), rows[:, 0], -1).astype(np.int8)


def build(table, plan, gain, weight, arm):
    if arm not in range(5):
        raise ValueError("Unknown policy")
    bundle = np.full(64, -1, np.int8)
    if arm == 0:
        return (
            (*compile_policy(table, plan, 0), bundle),
            np.full(256, -1, np.int8),
            None,
            None,
        )
    raw = gain @ weight
    score = np.round(raw, 12)
    np.put_along_axis(score, table["ranks"], -np.inf, axis=1)
    ranks = score.argmax(1)
    bound = mass = None
    if arm in (3, 4):
        value = raw[np.arange(256), ranks]
        if arm == 4:
            # Values above half are ineligible. Leaving all four branches
            # intact preserves an opportunity to share the third SQL call.
            value = np.where(np.repeat(authorized(ranks) >= 0, 4), 1.0, value)
        omit, bound, mass = limit(value, table["likelihood"].mean(1))
        ranks[omit] = -1
    if arm >= 2:
        bundle = authorized(ranks)
    options = {
        "choice": np.broadcast_to(ranks[:, None], (256, 4)),
        "after": plan["after"],
    }
    compiled = compile_policy(table, options, 2 if arm >= 3 else 1)
    return (*compiled, bundle), ranks, bound, mass


def run(db, order, past, compiled):
    first, second, third, extra, leaves, bundle = compiled
    sites, bits = [], []
    code = 0
    calls = 0

    def ask(chosen):
        nonlocal calls
        replies = db.observe(chosen, fresh=True)
        calls += 1
        answers = (past[chosen] ^ replies).tolist()
        sites.extend(chosen)
        bits.extend(answers)
        return answers

    for wave in (first, second):
        for bit in ask(order[wave[code]].tolist()):
            code = 2 * code + bit
    # Only these six previous bits are available at this point.
    ranks = third[code]
    next_rank = int(bundle[code])
    chosen = order[ranks].tolist()
    if next_rank >= 0:
        chosen.append(int(order[next_rank]))
    result = ask(chosen)
    code = 4 * code + 2 * result[0] + result[1]
    if next_rank >= 0:
        bit = result[2]
    elif extra.size and extra[code] >= 0:
        bit = ask([int(order[extra[code]])])[0]
    else:
        bit = 0
    out = np.empty(32, np.uint8)
    out[order] = np.unpackbits(leaves[code, bit])
    return out, sites, bits, calls


def measure(public, table, plan, gain, bank):
    seq = schedule()
    obs = {k: np.empty(seq.shape, np.int64) for k in ("wall", "cpu", "calls", "counts")}
    obs["sequence"] = seq
    for k in ("sites", "bits"):
        obs[k] = np.full((*seq.shape, 9), -1, np.int8)
    obs["decision"] = np.empty((*seq.shape, 32), np.uint8)
    obs["choice"] = np.empty((64, 256, 5), np.int8)
    obs["bundle"] = np.empty((64, 64, 5), np.int8)
    for k in ("skip", "bound"):
        obs[k] = np.empty((64, 2))
    for k in ("build", "storage"):
        obs[k] = np.empty((64, 5), np.int64)
    obs["order"], obs["weight"] = public["order"], public["weight"]
    obs["change"] = np.empty((64, 4, 64, 32), np.int8)
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    with Service(bank["left"][0, ::2], past) as db:
        for i, order in enumerate(obs["order"]):
            weight = obs["weight"][i, order] / 2
            policies = []
            for arm in range(5):
                start = perf_counter_ns()
                policy, ranks, bound, mass = build(table, plan, gain, weight, arm)
                obs["build"][i, arm] = perf_counter_ns() - start
                if arm >= 3:
                    obs["bound"][i, arm - 3] = bound
                    obs["skip"][i, arm - 3] = mass
                obs["choice"][i, :, arm] = ranks
                obs["bundle"][i, :, arm] = policy[-1]
                obs["storage"][i, arm] = sum(t.nbytes for t in policy)
                policies.append(policy)
            history, change = world(9189000 + i)
            np.testing.assert_array_equal(history, public["history"][i])
            obs["change"][i] = change
            if i == 0:
                for j in range(16):
                    db.stage(change[0, j])
                    for policy in policies:
                        run(db, order, past, policy)
            for r, j in np.ndindex(4, 64):
                db.stage(change[r, j])
                for arm in seq[i, r, j].tolist():
                    key = i, r, j, arm
                    policy = policies[arm]
                    c, w = process_time_ns(), perf_counter_ns()
                    answer, sites, bits, calls = run(db, order, past, policy)
                    v, t = perf_counter_ns(), process_time_ns()
                    obs["wall"][key] = v - w
                    obs["cpu"][key] = t - c
                    obs["decision"][key] = answer
                    obs["calls"][key] = calls
                    obs["counts"][key] = len(sites)
                    obs["sites"][key][: len(sites)] = sites
                    obs["bits"][key][: len(bits)] = bits
    return obs


def main(dest):
    out = dest / d.file(9189, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    obs = measure(
        d.read(9188),
        d.ninth.table.read(9128),
        d.ninth.read(9134),
        d.demand.read(9162)["gain"],
        d.source.read(9155),
    )
    d.io.save(
        out,
        {
            "run": 9189,
            "registration": d.REG,
            "sources": [d.PINS[n] for n in (9128, 9134, 9155, 9162, 9188)],
            "seed": 918904,
            "arms": d.ARMS,
            "regimes": d.ninth.table.REGIMES,
            "system": platform.system(),
            "machine": platform.machine(),
            "sqlite": sqlite3.sqlite_version,
            "numpy": np.__version__,
            "warmups": 16,
            "layout": "History, regime, map, method. Independent SQLite calls of at most three sites. Bundle rank indexed by first six answers. Choice indexed by first eight. Negative rank means absent. Bound and skip probability for ordinary and targeted caps. Build and inference clocks in ns. No model execution or publication cost.",
        },
        obs,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else d.io.ROOT)

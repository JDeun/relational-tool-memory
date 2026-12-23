"""R8512. Make the choice before each SQL read, independently for each policy."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayroute_data as data
from rtm_repair_memodayecho_extra import _PROBE
from rtm_repair_memodayflow_bayes import estimate
from rtm_repair_memodayflow_store import _schedule
from rtm_repair_memodaymix_filter import HELD, TRAIN, forecast, update
from rtm_repair_memodaythird_plan import joint
from rtm_repair_memodaytree_store import _install


def _tool(db, spec, panel, sku):
    """Private simulator. Only return the chosen values to the caller."""
    seed, streams, length, *_ = spec
    n = streams * length
    fork, item, korean = _schedule(*spec)
    np.testing.assert_array_equal(panel["item"], item)
    np.testing.assert_array_equal(panel["korean"], korean)
    _install(db, seed, panel["a"], panel["h"])
    rng = np.random.default_rng(seed + 2)
    initial = rng.integers(2, size=streams // 4)
    transition = rng.random((streams // 4, length - 1)) < HELD[0]
    state = (
        initial[:, None]
        + np.column_stack((np.zeros(len(initial), dtype=int), transition.cumsum(1)))
    ) % 2
    active = np.repeat(state, 4, axis=0).ravel()
    draws = rng.random((2, n))

    def query(rows, tools):
        result = np.empty(len(rows), dtype=np.int64)
        for i, (row, tool) in enumerate(zip(rows, tools, strict=True)):
            rate = HELD[1] if tool == active[row] else HELD[2]
            cached = draws[tool, row] < rate
            args = int(cached), int(fork[row]), int(row), int(sku[row])
            ((day,),) = db.execute(_PROBE, args).fetchall()
            result[i] = day
        return result

    return query


def run_branch(branch, selected, length, m, old, query):
    """Choose, observe and then update a private belief for the next read."""
    n = len(selected)
    if (
        branch not in (0, 1, 2)
        or not n
        or length <= 0
        or n % (4 * length)
        or selected.dtype.kind != "b"
        or selected.shape != (n,)
    ):
        raise ValueError("Invalid routing panel")
    groups = selected.reshape(-1, 4, length)
    if (
        not (groups.sum(1) == 1).all()
        or m.shape != (n,)
        or old.shape != (n,)
        or not ((m >= -1e-12) & (m <= 1 + 1e-12)).all()
    ):
        raise ValueError("Invalid query budget or match law")
    schedule = (np.arange(n).reshape(groups.shape) * groups).sum(1)
    p = np.full(len(groups), 0.5)
    streak = np.zeros(len(groups), dtype=np.int64)
    current = np.zeros_like(streak)
    route = np.full(n, -1, dtype=np.int64)
    extra = route.copy()
    for t, row in enumerate(schedule.T):
        if branch == 0:
            tools = (np.round(p, 12) > 0.5).astype(np.int64)
        elif branch == 1:
            tools = np.full(len(groups), t % 2, dtype=np.int64)
        else:
            tools = current.copy()
        route[row] = tools
        receipt = query(row, tools)
        if (
            receipt.shape != row.shape
            or receipt.dtype.kind not in "iu"
            or not ((receipt >= 0) & (receipt < 4)).all()
        ):
            raise ValueError("Bad receipt")
        extra[row] = receipt
        same = receipt == old[row]
        _, p = update(p, same, np.clip(m[row], 0, 1), TRAIN, tools == 1)
        streak = np.where(same, streak + 1, 0)
        flip = streak == 3
        current[flip] = 1 - current[flip]
        streak[flip] = 0
    return route, extra[None, :]


def collect(panel, plan, spec):
    _, streams, length, *_ = spec
    n = streams * length
    rows = np.arange(n)
    sku = plan["sku"]
    selected = plan["selected"][0]
    if (
        sku.shape != (n,)
        or sku.dtype.kind not in "iu"
        or not ((sku >= 0) & (sku < 4)).all()
        or (sku[:, None] == panel["probes"]).any()
    ):
        raise ValueError("Only a distinct diagnostic may be queried")
    prior = estimate(panel, length, *TRAIN)["prior"]
    mass = joint(panel, prior, *TRAIN[1:])
    old = panel["h"][rows, sku]
    m = mass[rows, sku, old].sum(1)
    branches = []
    with closing(sqlite3.connect(":memory:")) as db:
        query = _tool(db, spec, panel, sku)
        for branch in range(3):
            route, extra = run_branch(branch, selected, length, m, old, query)
            obs = {"route": route, "extra": extra}
            for wrong in (False, True):
                p = panel if not wrong else {**panel, "previous": plan["wrongPrevious"]}
                _, _, trust, fixed = forecast(p, sku, extra, length, route=route)
                obs["wrongTrust" if wrong else "trust"] = trust
                obs["wrongFixed" if wrong else "fixed"] = fixed
            branches.append(obs)
    return {k: np.stack([b[k] for b in branches]) for k in branches[0]}


def evaluate(data, base):
    d = data.read(base)
    observations = collect(data.panel(d), d, data.TEST)
    return {
        "run": base + 1,
        "registration": data.REG,
        "sources": [data.PINS[base]],
        "sqlite": sqlite3.sqlite_version,
        "layout": "Adaptive, alternating and three-match switch policies, separate one-read budgets. Routes and replies are -1 for unselected rows. Frozen routes also used on the incorrect ledger. No hidden source labels.",
    }, observations


def report():
    return evaluate(data, 8511)


if __name__ == "__main__":
    data.io.save(data.file(8512, "extra"), *report())

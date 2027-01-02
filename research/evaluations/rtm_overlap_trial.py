"""Shared two-test trial. A policy sees the old record and the two returned bits only."""

import json
import random
import sys
from pathlib import Path

import numpy as np
from rtm_overlap_memory import Bank, Encoder, Memory, Ridge, design, training
from rtm_overlap_policy import Plan
from rtm_overlap_prior import Direct, bind, empirical, recover, schedule, support
from rtm_overlap_tool import Session

NAMES = {"A": ("fir", "oak"), "B": ("red", "blue")}
STATIC = ("oracle", "fixed", "uniform", "stale", "marginal", "program")


def histories(records, backend):
    result = []
    rng = random.Random({"A": 513101001, "B": 513101002}[backend])
    for old in support(backend):
        record = records[old]
        key = recover(record, NAMES[backend], old % 14)
        assert key == recover(record, ("v", "u"), 13 - old % 14) == old
        names = rng.sample(range(1000000), 2)
        events = [(names[k // 7], k % 7, hit) for k, hit in enumerate(record["hits"])]
        rng.shuffle(events)
        assert bind(names, events) == key
        assert key not in support("train") and (key % 8) * 8 + key // 8 not in support(
            "train"
        )
        result.append(key)
    return result


def learned_mass(keys, bank, actions=None, values=None):
    """Deduplicate identical observed prefixes, never unobserved outcomes."""
    if actions is None:
        actions = values = np.zeros((len(keys), 0), dtype=int)
    estimates = {}
    result = []
    for k, aa, bb in zip(keys, actions, values, strict=True):
        log = tuple(zip(aa.tolist(), bb.tolist(), strict=True))
        if (k, log) not in estimates:
            mem = Memory(bank, k)
            for act, bit in log:
                mem.put(act, bit)
            estimates[k, log] = mem.prior()
        result.append(estimates[k, log])
    # Fixed precision for summing tied branches. All outcomes keep support.
    return np.maximum(1, np.rint(np.asarray(result) * 1e12))


def corrections(keys, bank, plan, i, a):
    """Unscored toggle of a single recorded bit after the live decisions."""
    report = {
        "prefixes": 0,
        "undo": 0,
        "isolated": 0,
        "withdraw_and_reapply": 0,
        "choice_changed": 0,
        "prediction_changed": 0,
    }
    for k, act, bit in sorted(
        set(zip(keys.tolist(), i.tolist(), a.tolist(), strict=True))
    ):
        m = Memory(bank, k)
        initial = m.snapshot()
        untouched = m.slots[act // 7]

        def decision(flag, m=m, act=act, untouched=untouched):
            m.put(act, flag)
            assert m.slots[act // 7] is untouched
            prior = np.maximum(1, np.rint(m.prior()[None, :] * 1e12))
            j = int(plan.second(prior, [act], [flag])[0])
            answer = int(plan.predict(prior, [[act]], [[flag]])[0])
            return m.snapshot(), j, answer

        erroneous = decision(1 - bit)
        corrected = decision(bit)
        undone = decision(1 - bit)
        redone = decision(bit)
        m.remove(act)
        assert np.array_equal(initial, m.snapshot()) and not m.events
        replay = decision(bit)
        report["withdraw_and_reapply"] += 1
        for r, s in ((erroneous, undone), (corrected, redone), (corrected, replay)):
            assert np.array_equal(r[0], s[0]) and r[1:] == s[1:]
        report["prefixes"] += 1
        report["isolated"] += 1
        report["undo"] += 1
        report["choice_changed"] += int(erroneous[1] != corrected[1])
        report["prediction_changed"] += int(erroneous[2] != corrected[2])
    return report


def policy(backend, records, history, plan, method, *, prior=None, bank=None):
    if (prior is None) == (bank is None):
        raise ValueError("expected one source of beliefs")
    initial = learned_mass(history, bank) if bank else prior
    if method == "fixed":
        first, second = plan.first(initial, fixed=True)
    else:
        first = plan.first(initial)
    # The entire first wave is committed before creating the current tools.
    ids = np.repeat(history, 64)
    i = np.repeat(first, 64)
    now = np.tile(np.arange(64), len(history))
    tools = [Session(backend, divmod(int(z), 8)) for z in now]
    a = np.array(
        [tool.probe(int(action)) for tool, action in zip(tools, i, strict=True)]
    )
    base = np.repeat(initial, 64, axis=0)
    after = learned_mass(ids, bank, i[:, None], a[:, None]) if bank else base
    j = np.repeat(second, 64) if method == "fixed" else plan.second(after, i, a)
    b = np.array(
        [tool.probe(int(action)) for tool, action in zip(tools, j, strict=True)]
    )
    actions = np.stack((i, j), axis=1)
    values = np.stack((a, b), axis=1)
    updated = learned_mass(ids, bank, actions, values) if bank else base
    pred = plan.predict(updated, actions, values)
    for tool, z in zip(tools, now, strict=True):
        if tool.targets() != records[z]["labels"]:
            raise AssertionError("session mismatch")
    matrix = np.stack((ids, now, i, a, j, b, pred), axis=1)
    checks = {}
    if bank:
        checks["second_changed"] = int(np.count_nonzero(plan.second(base, i, a) != j))
        checks["answer_changed"] = int(
            np.count_nonzero(plan.predict(base, actions, values) != pred)
        )
        checks["prefix_edits"] = corrections(ids, bank, plan, i, a)
    return matrix.tolist(), checks


def trial(catalog):
    if not __debug__:
        raise ValueError("requires checks")
    import torch

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train = catalog["train"]
    counts = empirical(train)
    direct = Direct(counts)
    plan = Plan(train)
    keys, labels = training(counts)
    info = {"estimated": direct.fit, "training_rows": len(keys)}
    result = {}
    names = {}
    for backend in ("A", "B"):
        records = catalog[backend]
        history = histories(records, backend)
        names[backend] = history
        w = schedule(backend)
        trials = {
            "mass": {str(k): ws for k, ws in w.items()},
            "rows": {},
            "checks": {"bound_names": len(history)},
        }
        for method in STATIC:
            if method in ("oracle", "fixed"):
                prior = np.asarray([w[h] for h in history])
            else:
                prior = np.stack([direct.prior(h, method) for h in history])
            trials["rows"][method], _ = policy(
                backend, records, history, plan, method, prior=prior
            )
        result[backend] = trials

    def run_model(method, bank):
        for tag, panel in result.items():
            rows, checks = policy(
                tag, catalog[tag], names[tag], plan, method, bank=bank
            )
            panel["rows"][method] = rows
            panel["checks"][method] = checks

    run_model("linear", Bank(Ridge(design(keys), labels)))
    for tag in ("06", "17"):
        encoder = Encoder(tag)
        internal = encoder.encode(keys, "q")
        external = encoder.encode(keys, "external")
        assert np.array_equal(internal, external)
        info[tag] = {**encoder.meta, "training_equal": len(internal)}
        fit = Ridge(internal, labels)
        for mode in ("q", "external", "erase", "reverse", "late"):
            read = Ridge(encoder.encode(keys, mode), labels) if mode == "late" else fit
            run_model(mode + tag, Bank(read, encoder, mode))
        for panel in result.values():
            assert panel["rows"]["q" + tag] == panel["rows"]["external" + tag]
            assert panel["checks"]["erase" + tag]["second_changed"] == 0
            assert panel["checks"]["erase" + tag]["answer_changed"] == 0
        del internal, external, encoder, read, fit
    return {"panels": result, "info": info}


if __name__ == "__main__":
    print(
        json.dumps(
            trial(json.loads(Path(sys.argv[1]).read_bytes())),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )

"""R1381–96. Assign disjoint anonymous histories before any target execution."""

import argparse
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
import rtm_pair_receipt as receipt
import rtm_trust_local_inputs as source
import rtm_trust_unique_fresh as fresh
import torch

plan, blind, b, digest = source.plan, source.blind, source.b, source.digest
select, compat = source.archive.study.select, source.archive.study
root = source.root
OBS = root / "rtm-autoresearch-1381-observations.json.gz"
DIRECT = root / "rtm-autoresearch-1381-direct.json.gz"


def layout(v, run, split):
    assert v in fresh.VERSIONS and run in (795, 796)
    all_ids = list(range(8))
    Random(f"R1381/recipient/{v}/{run}").shuffle(all_ids)
    users, donors = sorted(all_ids[:4]), all_ids[4:]
    rng = Random(f"R1381/records/{v}/{run}/{split}")
    assignments = list(product((0, 1), repeat=2))
    rng.shuffle(assignments)
    rng.shuffle(donors)
    legal = [
        z
        for z in product((0, 1), repeat=4)
        if sum(z) == 2
        and sum(pair[j] for pair, j in zip(assignments, z, strict=True)) == 2
    ]
    choices = rng.choice(legal)
    result = []
    for g, pair, j in zip(users, assignments, choices, strict=True):
        result.append((g, tuple(g if match else donors.pop() for match in pair), j))
    assert not donors
    return result


def assigned(v, data, verify=False):
    for version in (795, 796):
        fresh.provider.select_fixture(version)
        scopes = data["groups"][str(version)]
        lookup = {(s["split"], s["group"]): s for s in scopes}
        assert len(scopes) == len(lookup) == 16
        for split in fresh.provider.SPLITS:
            for g, origins, which in layout(v, version, split):
                current = lookup[split, g]
                prior = [lookup[split, j] for j in origins]
                if verify:
                    linked = [
                        receipt.open_record(s, current, i) for i, s in enumerate(prior)
                    ]
                    assert linked == [g == j for j in origins]
                    yield linked[which]
                else:
                    yield version, current, prior, which


def read(weights, s, records, which, h, cut):
    # Both records are unlabeled calibration masks. No record IDs or assignments
    # are passed to the filter. Only this recipient's live observations are used.
    steps = [k for k, row in enumerate(s["rows"]) if "degraded" in row]
    selected = {(s["split"], s["group"]): records}
    assert select.budget.history.replay.checks.replay.pair.PAIRS[0] == (0, 0)

    def stream(use):
        initial, inputs, ledger = select.budget.history.initialize(
            weights, s, selected, 0, which, use, steps
        )
        return blind.replay(initial, inputs[2], ledger, h)

    (a, c, d), drift = blind.case(stream(True), stream(False), cut)
    pair = [weights.posterior([r])[0].numpy() for r in records]
    factor = compat.factor(pair[which], pair[1 - which], weights.prior.numpy())
    return a.clip(0, 1), c.clip(0, 1), d, factor, drift


def forecasts(a, c, d, factors):
    weights = blind.policies(d)
    for k in plan.run.MODES:
        weights[k] = np.stack(
            [
                plan.run.schedule(q, x, k)[0]
                for q, x in zip(weights["posterior"], d, strict=True)
            ]
        )
    arms = {k: (w * a + (1 - w) * c).tolist() for k, w in weights.items()}
    doc = {"predictions": arms, "delta": d, "weight": weights["posterior"]}
    other = compat.forecast(factors, doc)
    arms.update({"prior_" + k: v for k, v in other["forecasts"].items()})
    x, odds, _ = source.features(d, a, c)
    assert x.shape == (16, 64, 8) and len(arms) == 18
    return {
        "predictions": arms,
        "x": x.tolist(),
        "odds": odds.tolist(),
        "factors": factors.tolist(),
    }


def cohort(v, data):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, key = plan.panel.source.learn()
    records, attempts, rows = [], [], []
    with fresh.active(v):
        for _, s, origins, j in assigned(v, data):
            pair = []
            for n, origin in enumerate(origins):
                events = origin["events"] + [origin["donor"]]
                records.append(events[n]["instance"])
                pair.append(
                    fresh.provider.calibration_masks(
                        origin["meta"], events, origin["split"], origin["group"]
                    )[n]
                )
            attempts.extend(x["query"]["attempt"] for x in s["rows"])
            rows.append(read(weights, s, pair, j, h[3:4], 1 + (v + len(rows)) % 63))
    a, c, d, factors, errors = map(np.asarray, zip(*rows, strict=True))
    assert len(set(records)) == len(records) == 32
    assert len(set(attempts)) == len(attempts) == 1024
    return {
        "version": v,
        "training": key,
        "observations": digest(data),
        "instances": records,
        "ids": attempts,
        "drift": float(errors.max()),
        **forecasts(a, c, d, factors),
    }


def history():
    earlier = plan.history()
    last = b.fresh.read(plan.OBS)
    assert digest(last) == b.fresh.read(plan.PRED)["observations"]
    assert plan.validate(last["entries"], earlier) == last["ids"]
    earlier.update(x for e in last["entries"] for x in plan.panel.attempts(e))
    assert len(earlier) == 192768
    return earlier


def validate(items, outputs):
    old = history()
    ids = [x for item in items for x in plan.panel.attempts(item)]
    assert len(set(ids)) == len(ids) == 32768 and old.isdisjoint(ids)
    selected = []
    records = []
    for v, item, p in zip(fresh.VERSIONS, items, outputs, strict=True):
        assert (
            item["version"] == p["version"] == v
            and digest(item["data"]) == p["observations"]
        )
        assert set(p["ids"]).issubset(plan.panel.attempts(item))
        assert p["drift"] <= 1e-10 and len(p["predictions"]) == 18
        selected.extend(p["ids"])
        records.extend(p["instances"])
    assert len(set(records)) == len(records) == 512
    assert len(set(selected)) == len(selected) == 16384
    return {
        k: digest(sorted(x))
        for k, x in (
            ("old", old),
            ("all", ids),
            ("ids", selected),
            ("instances", records),
        )
    }


def gather(folder):
    entries = []
    preds = []
    for v in fresh.VERSIONS:
        raw = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        entries.append({"version": v, "data": raw})
        preds.append(b.fresh.read(folder / f"r{v}-direct.json.gz"))
    obs = {"run": 1381, "entries": entries, "checks": validate(entries, preds)}
    return obs, {"run": 1381, "observations": digest(obs), "entries": preds}


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=fresh.VERSIONS)
    args = parser.parse_args()
    v, folder = args.cohort, args.folder
    if v:
        doc = cohort(v, b.fresh.read(folder / f"r{v}-unlabelled.json.gz"))
        outputs = [(folder / f"r{v}-direct.json.gz", doc)]
    else:
        outputs = list(zip((OBS, DIRECT), gather(folder), strict=True))
    for path, record in outputs:
        if not path.exists():
            b.fresh.write(path, record)
        assert b.fresh.read(path) == record
        print(path.name, digest(record), record.get("drift", ""), flush=True)

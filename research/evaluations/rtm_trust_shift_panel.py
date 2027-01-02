"""R1412–1443. Separate unlabelled support and live receiver records before prediction."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_shift_layout as layout
import torch

pool, fresh, trial, digest = layout.pool, layout.fresh, layout.trial, layout.digest
panel, b = trial.panel, pool.b
OBS = pool.root / "rtm-autoresearch-1412-observations.json.gz"
INPUT = pool.root / "rtm-autoresearch-1412-inputs.json.gz"


def cohort(v, raw):
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    h, key = panel.plan.panel.source.learn()
    result = {"version": v, "observations": digest(raw), "training": key}
    all_ids, records = [], []
    with fresh.active(v):
        for role in layout.ROLES:
            attempts, instances, rows = [], [], []
            for current, sources, which in layout.assigned(v, raw, role):
                pair = []
                for j, source in enumerate(sources):
                    events = source["events"] + [source["donor"]]
                    instances.append(events[j]["instance"])
                    pair.append(
                        fresh.provider.calibration_masks(
                            source["meta"], events, source["split"], source["group"]
                        )[j]
                    )
                attempts.extend(x["query"]["attempt"] for x in current["rows"])
                cut = 1 + (v + len(rows)) % 63
                rows.append(panel.read(weights, current, pair, which, h[3:4], cut))
            a, c, d, factor, err = map(np.asarray, zip(*rows, strict=True))
            assert a.shape == c.shape == d.shape == (8, 64)
            assert len(instances) == 16 and len(attempts) == 512
            assert err.max() <= 1e-10
            item = {
                "attempts": attempts,
                "instances": instances,
                "drift": float(err.max()),
            }
            # The downstream calibration input is just eight final log likelihood ratios.
            if role == "calibration":
                item["logs"] = np.cumsum(d, axis=-1)[:, -1].tolist()
            else:
                x, odds, _ = panel.source.features(d, a, c)
                item.update(
                    {
                        "x": x.tolist(),
                        "odds": odds.tolist(),
                        "force": a.tolist(),
                        "ignore": c.tolist(),
                        "delta": d.tolist(),
                        "factors": factor.tolist(),
                    }
                )
            result[role] = item
            all_ids.extend(attempts)
            records.extend(instances)
    assert len(set(all_ids)) == 1024 and len(set(records)) == 32
    return result


def historical():
    seal = json.loads(trial.SEAL.read_bytes())
    assert digest(seal) == pool.sensitivity.KEY
    obs, base = (b.fresh.read(p) for p in (panel.OBS, panel.DIRECT))
    assert digest(obs) == seal["observations"] == base["observations"]
    assert digest(base) == seal["direct"]
    ids = panel.history()
    ids.update(k for e in obs["entries"] for k in panel.plan.panel.attempts(e))
    assert len(ids) == 225536
    records = [k for e in base["entries"] for k in e["instances"]]
    assert len(set(records)) == len(records) == 512
    flags = []
    for item in obs["entries"]:
        v = item["version"]
        with trial.fresh.active(v):
            flags.append(list(panel.assigned(v, item["data"], verify=True)))
    return ids, set(records), base["entries"], flags


def validate(raw, outputs):
    old, records, base, flags = historical()
    all_ids = []
    fresh_records = []
    assigned = {role: [] for role in layout.ROLES}
    priors = []
    for v, item, pred in zip(fresh.VERSIONS, raw, outputs, strict=True):
        assert item["version"] == pred["version"] == v
        assert pred["observations"] == digest(item["data"])
        ids = panel.plan.panel.attempts(item)
        assert len(ids) == 2048
        all_ids.extend(ids)
        for role in layout.ROLES:
            z = pred[role]
            assert set(z["attempts"]) <= set(ids) and z["drift"] <= 1e-10
            assigned[role].extend(z["attempts"])
            fresh_records.extend(z["instances"])
        priors.append(layout.history(v, base, flags))
    for j in range(0, 32, 16):
        assert priors[j : j + 8] == priors[j + 8 : j + 16]
    assert len(set(all_ids)) == len(all_ids) == 65536 and old.isdisjoint(all_ids)
    assert len(set(fresh_records)) == len(fresh_records) == 1024 and records.isdisjoint(
        fresh_records
    )
    assert all(len(set(k)) == len(k) == 16384 for k in assigned.values())
    assert set(assigned["calibration"]).isdisjoint(assigned["target"])
    hashes = {
        k: digest(sorted(z))
        for k, z in (
            {"old": old, "all": all_ids, "records": fresh_records} | assigned
        ).items()
    }
    return priors, hashes


def gather(folder):
    entries = []
    outputs = []
    for v in fresh.VERSIONS:
        entries.append(
            {"version": v, "data": b.fresh.read(folder / f"r{v}-unlabelled.json.gz")}
        )
        outputs.append(b.fresh.read(folder / f"r{v}-panel.json.gz"))
    priors, checks = validate(entries, outputs)
    doc = {"run": 1412, "entries": entries, "checks": checks}
    return doc, {
        "run": 1412,
        "observations": digest(doc),
        "entries": outputs,
        "history": priors,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--cohort", type=int, choices=fresh.VERSIONS)
    args = p.parse_args()
    torch.set_num_threads(1)
    folder, v = args.folder, args.cohort
    if v:
        data = b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        pairs = [(folder / f"r{v}-panel.json.gz", cohort(v, data))]
    else:
        pairs = zip((OBS, INPUT), gather(folder), strict=True)
    for path, doc in pairs:
        if not path.exists():
            b.fresh.write(path, doc)
        assert b.fresh.read(path) == doc
        print(path.name, digest(doc), flush=True)

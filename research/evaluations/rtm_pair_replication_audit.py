"""Verify the four sealed replication cohorts and compute a prespecified stratified interval."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_pair_probe_audit as prior
import rtm_pair_replication as rep

study = rep.protocol
ROOT = study.fit.ROOT
SEED = 82701
DIRECT = "direct"


def verify_cohort(v):
    prefix = ROOT / f"rtm-autoresearch-{v}"
    ref = json.loads(Path(f"{prefix}-forecast-commitment.json").read_bytes())
    arc = study.b.fresh.read(Path(f"{prefix}-probe-evidence.json.gz"))
    s = arc["sealed"]
    assert ref["commitment"] == arc["seal"] == study.digest(s)
    assert ref["runs"] == s["runs"] == [v]
    assert ref["actions"] == study.digest(s["actions"]) and ref["inputs"] == study.digest(s["rows"])
    assert ref["predictions"] == study.digest(s["predictions"])
    assert ref["attempts"] == s["data"]["attempts"]
    assert s["training"].keys() == set(study.check.VERSIONS)
    for k, seal in s["training"].items():
        old = json.loads((ROOT / f"rtm-autoresearch-{k}-forecast-commitment.json").read_bytes())
        assert seal == old["commitment"]
    with rep.activate(v):
        assert ref["sources"] == s["sources"] == study.sources()
        result = study.evaluate(arc)
    mac, gb = [json.loads(Path(f"{prefix}-probe{suffix}.json").read_bytes()) for suffix in ("", "-gb10")]
    assert result == mac
    values = list(prior.prior.prev.differences(mac, gb))
    assert max(values) <= 1e-12
    ids = {r["receipt"]["attempt"] for row in arc["outcomes"].values() for r in row}
    assert len(ids) == 2048
    return ids, result, {"floats": len(values), "different": sum(x > 0 for x in values), "maxAbs": max(values)}


def bootstrap(blocks):
    blocks = np.asarray(blocks)
    assert blocks.shape == (4, 4)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(4, size=(50000, 4, 4))
    estimates = blocks[np.arange(4)[None, :, None], draw].mean((1, 2))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def summarize(rows, arm):
    assert len(rows) == 4
    direct = arm == DIRECT
    key, control = ("value", "uniform") if direct else ("internal", "value")
    reports = [r["direct"] if direct else r["models"][arm] for r in rows]
    brier = {k: float(np.mean([r["scores"][k]["early"] for r in reports])) for k in reports[0]["scores"]}
    gain = {k: v - brier[key] for k, v in brier.items() if k not in ("both", key)}
    blocks = np.array([r["blocks"] for r in reports])
    byFamily = blocks.mean(-1)
    np.testing.assert_allclose(byFamily, [r["gains"][control] for r in reports], atol=1e-12, rtol=0)
    bounds = bootstrap(blocks)
    novel = float(np.mean([r["novel"] for r in reports]))
    controls = ("uniform", "uncertainty") if direct else tuple(gain)
    passed = min(gain[k] for k in controls) >= 0.0005 and gain["none"] >= 0.001 and bounds[0] > 0 and novel >= 0
    clean = all(r.get("ordinaryPreserved", False) for r in reports) if not direct else None
    if not direct:
        passed = bool(passed and clean and sum(byFamily > 0) >= 3)
    return {
        "brier": brier,
        "gain": gain,
        "reference": control,
        "byFamily": byFamily.tolist(),
        "bounds": bounds,
        "novel": novel,
        "ordinaryPreserved": clean,
        "pass": passed,
    }


def historical():
    counts = prior.audit()
    ids = set()
    for v in counts["perCollection"]:
        (path,) = ROOT.glob(f"rtm-autoresearch-{v}-*-evidence.json.gz")
        other = study.b.fresh.read(path)["outcomes"]
        if isinstance(other, dict):
            other = [r for row in other.values() for r in row]
        ids.update(p["receipt"]["attempt"] for p in other)
    assert len(ids) == counts["uniqueTargets"]
    return ids


def before(folder):
    ids = historical()
    for v in rep.families:
        data = study.b.fresh.read(folder / f"{v}-data.json.gz")
        requests = [r["query"]["attempt"] for scopes in data["groups"].values() for s in scopes for r in s["rows"]]
        assert len(requests) == len(set(requests)) == 2048 and ids.isdisjoint(requests)
        assert data["attempts"] == study.digest(requests)
        ids.update(requests)
    print(len(ids))


def audit():
    ids = historical()
    rows = []
    diff = {}
    for v in rep.families:
        fresh, row, delta = verify_cohort(v)
        assert ids.isdisjoint(fresh)
        ids.update(fresh)
        rows.append(row)
        diff[str(v)] = delta
    models = {k: summarize(rows, k) for k in study.fit.lm.infer.MODELS}
    return {
        "runs": list(rep.families),
        "seals": [r["seal"] for r in rows],
        "hostDifferences": diff,
        "seed": SEED,
        "totalUnique": len(ids),
        "fresh": 8192,
        "primary": 1024,
        "blocks": 16,
        "direct": summarize(rows, DIRECT),
        "models": models,
        "internalPass": all(m["pass"] for m in models.values()),
        "releaseEligible": False,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--before", type=Path)
    args = p.parse_args()
    if args.before:
        before(args.before)
    else:
        study.b.decoder.print_report(audit())

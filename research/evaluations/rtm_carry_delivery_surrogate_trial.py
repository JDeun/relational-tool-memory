"""R2047–2048. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_surrogate_commitment as seal
import rtm_carry_delivery_transfer as old
import torch

panel, trial = seal.panel, seal.features.stop.trial
fresh = panel.fresh
provider = fresh.provider
repo = Path(__file__).resolve().parents[2]


def decode(item, arc, key):
    v = item["version"]
    assert arc["run"] == v and arc["seal"] == key
    assert len(arc["publication"]) == 40 and set(arc["outcomes"]) == {"795", "796"}
    ids, labels, phases = [], [], []
    with fresh.active(v):
        for run in (795, 796):
            provider.select_fixture(run)
            groups = item["data"]["groups"][str(run)]
            packets = arc["outcomes"][str(run)]
            assert len(packets) == len(groups) == 16
            for group in groups:
                meta, split, g = group["meta"], group["split"], group["group"]
                replies = packets[meta["name"]]
                ids.extend(p["receipt"]["attempt"] for p in replies)
                labels.append(
                    [
                        provider.verified_outcome(meta, row, p, key, split)
                        for row, p in zip(group["rows"], replies, strict=True)
                    ]
                )
                phase = np.zeros(64, int)
                if run == 795:
                    start, end, _ = provider.excursion(provider.domain(split), g)
                    if v >= 2039:
                        assert (
                            2 <= start <= 7 or 38 <= start <= 43
                        ) and 5 <= end - start <= 15
                    else:
                        assert 4 <= start <= 36 and 8 <= end - start <= 20
                    kind = 2 if provider.faulty_channel(split, g) else 1
                    phase[start:end] = kind
                    phase[end:] = kind + 2
                phases.append(phase)
    assert ids == panel.prior.panel.attempts(item) and np.shape(labels) == (32, 64)
    return np.asarray(labels), np.array(phases)


def acquire(items, key):
    head = panel.prior.previous.prev.timing.panel.signed.published(
        [seal.SEAL, *seal.paths()]
    )
    git = Path(
        subprocess.check_output(
            ["git", "rev-parse", "--absolute-git-dir"], cwd=repo, text=True
        ).strip()
    )
    for item in items:
        v = item["version"]
        path = seal.target(v)
        if path.exists():
            decode(item, panel.b.fresh.read(path), key)
            continue
        records = {}
        with fresh.active(v):
            for run in (795, 796):
                provider.select_fixture(run)
                base = git / f"rtm-surrogate-{v}-{run}"
                part = base.with_suffix(".json.gz")
                if not part.exists():
                    with base.with_suffix(".started").open("x") as f:
                        f.write(head + " " + key + "\n")
                    data = provider.outcomes_for(item["data"]["groups"][str(run)], key)
                    panel.b.fresh.write(
                        part, {"key": key, "head": head, "packets": data}
                    )
                raw = panel.b.fresh.read(part)
                assert raw["key"] == key and raw["head"] == head
                records[str(run)] = raw["packets"]
        arc = {"run": v, "seal": key, "publication": head, "outcomes": records}
        decode(item, arc, key)
        panel.b.fresh.write(path, arc)
        print(v, seal.sha(path), flush=True)


def scenarios():
    raw = np.eye(17)[0]
    iid = np.eye(17)[1:5].mean(0)
    persistent = np.eye(17)[5:9].mean(0)
    burst = np.eye(17)[9:].mean(0)
    mix = 0.5 * raw + 0.25 * (iid + persistent)
    np.testing.assert_array_equal(mix[:9], seal.features.reuse.W)
    return {
        "mixture": mix,
        "burst": burst,
        "original": raw,
        "iid20": iid,
        "persistent": persistent,
    }


def ratio(delta, mask, w, draws):
    den = np.einsum("hpt,p->h", mask, w)
    sums = np.einsum("hpt,p->h", delta * mask, w)
    total = draws @ den
    if den.sum() == 0:
        return {"weightedCount": 0.0, "mean": None, "bounds": None}
    g = total > 0
    q = (draws @ sums)[g] / total[g]
    return {
        "weightedCount": float(den.sum()),
        "mean": float(sums.sum() / den.sum()),
        "bounds": np.quantile(q, [0.025, 0.975]).tolist(),
        "valid": int(g.sum()),
    }


def compare(pred, risk, w, draws):
    names = seal.NAMES
    i = names.index("previous")
    j = names.index("distilled")
    full = np.ones((128, 64), bool)
    effect = old.effect(risk[j] - risk[i], full, draws)

    def distance(k):
        return float(np.einsum("hpt,p->ht", np.abs(pred[k] - pred[i]), w).mean())

    d = distance(j)
    scale = distance(names.index("keep"))
    tangent = distance(names.index("tangent"))
    assert scale > 0 and abs(effect["mean"]) <= 2 * d + 1e-12
    lo, hi = effect["bounds"]
    return {
        "internalGain": effect,
        "absolute": d,
        "referenceChange": scale,
        "relative": d / scale,
        "tangent": tangent,
        "closer": d < tangent,
        "equivalent": lo > -0.00005 and hi < 0.00005 and d / scale < 0.1,
    }


def grade(pred, added, y, phase, matched, novel, seed):
    assert pred.shape == (len(seal.NAMES), 128, 17, 64)
    assert y.shape == phase.shape == (128, 64) and np.isin(y, [0, 1]).all()
    draws = old.draws(seed)
    names = seal.NAMES
    assert names[0] == "internal" and names[-1] == "keep"
    full = np.ones_like(phase, bool)
    protect = {
        k: matched[:, None] & (phase == j) for j, k in enumerate(trial.PROTECT[:4], 1)
    }
    protect.update(unmatched=full & ~matched[:, None], novel=full & novel[:, None])
    costs = (pred - y[:, None, :]) ** 2
    cases = {}
    for k, w in scenarios().items():
        risk = np.einsum("ahpt,p->aht", costs, w, optimize=True)
        gains = {
            n: old.effect(risk[i] - risk[0], full, draws)
            for i, n in enumerate(names)
            if i
        }
        assert gains["keep"] == gains["relationOff"]
        row = cases[k] = {
            "brier": dict(zip(names, risk.mean((1, 2)).tolist(), strict=True)),
            "gain": gains,
            "substitution": compare(pred, risk, w, draws),
            "afterConfirmation": ratio(
                costs[names.index("erased")] - costs[0], added, w, draws
            ),
        }
        if k in ("mixture", "burst"):
            row["protected"] = {
                key: old.effect(risk[-1] - risk[0], mask, draws)
                for key, mask in protect.items()
            }
    main = cases["mixture"]
    gates = {
        "margin": all(z["mean"] >= 0.0005 for z in main["gain"].values()),
        "paired": all(z["bounds"][0] > 0 for z in main["gain"].values()),
        "protected": all(
            z["n"] > 0 and z["mean"] >= 0 for z in main["protected"].values()
        ),
        "original": cases["original"]["gain"]["keep"]["mean"] >= -0.0005,
    }
    return {
        "cases": cases,
        "secondaryGates": gates,
        "secondaryPass": all(gates.values()),
    }


def report(items, key, pred, added):
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        arc = panel.b.fresh.read(seal.target(v))
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {
            "sha256": seal.sha(seal.target(v)),
            "publication": arc["publication"],
        }
    assert len({r["publication"] for r in sources.values()}) == 1
    matched = np.asarray([item["matched"] for item in items], bool).reshape(256)
    novel = np.asarray([item["data"]["novel"] for item in items], bool).reshape(256)
    panels = {}
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * j + 128)
        panels[k] = grade(
            pred[:, s],
            added[s],
            np.concatenate(ys)[s],
            np.concatenate(phases)[s],
            matched[s],
            novel[s],
            seal.SEEDS[j],
        )
    primary = [r["cases"]["mixture"]["substitution"] for r in panels.values()]
    secondary = all(r["secondaryPass"] for r in panels.values())
    equivalent = all(r["equivalent"] for r in primary)
    return {
        "run": 2048,
        "sources": sources,
        "seal": key,
        "targets": 16384,
        "histories": 256,
        "panels": panels,
        "equivalent": equivalent,
        "secondaryPass": secondary,
        "predictionMet": equivalent
        and all(r["closer"] for r in primary)
        and not secondary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--acquire")
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = seal.load()
    if args.acquire:
        assert args.acquire == data[1]
        acquire(data[0], data[1])
    else:
        print(json.dumps(report(*data), sort_keys=True, indent=2, allow_nan=False))

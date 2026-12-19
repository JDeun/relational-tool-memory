"""R2738–2739. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_current_boundary_seal as seal
import rtm_carry_online_current_trust_sensitivity as simultaneous
import torch

panel = seal.panel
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
                    if v >= 2725:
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
                base = git / f"rtm-boundary-review-{v}-{run}"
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


def draws(seed):
    rng = np.random.default_rng(seed)
    return (
        rng.multinomial(32, np.full(32, 1 / 32), size=(seal.DRAWS, 4))
        .reshape(seal.DRAWS, 128)
        .astype(float)
    )


frozen = seal.frozen
NAMES = frozen.NAMES
W = frozen.fit.train.W
TARGETS = ("all", "matchedReturn")


def effect(delta, mask, sample):
    sizes = mask.sum(-1)
    n = int(sizes.sum())
    if not n:
        return {"n": 0, "mean": None, "bounds": None, "valid": 0}, None
    den = sample @ sizes
    ok = den > 0
    total = (delta * mask).sum(-1)
    values = (sample @ total)[ok] / den[ok]
    return {
        "n": n,
        "mean": float(total.sum() / n),
        "valid": len(values),
        "bounds": np.quantile(values, [0.025, 0.975]).tolist() if len(values) else None,
    }, values if ok.all() else None


PRIMARY = ("sameOnly", "relationOff", "direct", "full")
NEUTRAL = ("neutralOff", "neutralDirect", "internal", "full")


def evaluate(doc, s, y, phase, matched, novel, seed):
    assert y.shape == phase.shape == (128, 64)
    sample = draws(seed)
    masks = {
        "all": np.ones_like(phase, bool),
        "matchedReturn": (phase == 3) & matched[:, None],
        "change": phase == 1,
        "fault": phase == 2,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], phase.shape),
    }
    results, primary, secondary = {}, [], []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :, s]
        risk = dict(
            zip(
                NAMES,
                np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, W),
                strict=True,
            )
        )
        rows = {}
        for name in (*frozen.CANDIDATES, "sameOnly", "neutral"):
            if name == "neutral":
                controls = main = NEUTRAL
            elif name == "sameOnly":
                controls = main = ("full",)
            else:
                controls = (*frozen.CONTROLS, name + "-fast")
                main = PRIMARY
            gains = {}
            for other in controls:
                gains[other] = {}
                for key in TARGETS:
                    r, v = effect(risk[other] - risk[name], masks[key], sample)
                    gains[other][key] = r
                    if other in main:
                        dest = secondary if name == "neutral" else primary
                        dest.append((f"{schedule}/{name}/{other}/{key}", r["mean"], v))
            protection = {
                k: effect(risk["none"] - risk[name], masks[k], sample)[0]
                for k in seal.PROTECT
            }
            rows[name] = {"gains": gains, "protect": protection}
        results[schedule] = {
            "candidates": rows,
            "brier": {k: float(v.mean()) for k, v in risk.items()},
        }
    return results, primary, secondary


def family(tests, other):
    labels = [
        f"{env}/{s}/{name}/{o}/{phase}"
        for env in ("usual", "shifted")
        for s in frozen.SCHEDULES
        for name, controls in other.items()
        for o in controls
        for phase in TARGETS
    ]
    assert len(tests) == len(labels) == len(set(labels))
    output = {}
    for label, (tag, m, _) in zip(labels, tests, strict=True):
        assert label.split("/", 1)[1] == tag
        output[label] = {"mean": m, "lower": None}
    crit = None
    if all(
        m is not None and v is not None and len(v) == seal.DRAWS and np.ptp(v) > 0
        for _, m, v in tests
    ):
        crit, lo = simultaneous.simultaneous(
            np.array([m for _, m, _ in tests]),
            np.column_stack([v for _, _, v in tests]),
        )
        if lo is not None:
            for label, z in zip(labels, lo, strict=True):
                output[label]["lower"] = float(z)
    return {"critical": crit, "contrasts": output}


def decide(tests, aux, rows):
    assert len(tests) == 136 and len(aux) == 32
    main = family(
        tests, {**dict.fromkeys(frozen.CANDIDATES, PRIMARY), "sameOnly": ("full",)}
    )
    second = family(aux, {"neutral": NEUTRAL})
    result = {}
    for name in (*frozen.CANDIDATES, "sameOnly", "neutral"):
        data = second if name == "neutral" else main
        missing = data["critical"] is None
        subset = [
            (label.split("/"), r["lower"])
            for label, r in data["contrasts"].items()
            if label.split("/")[2] == name
        ]
        protect = [
            s["candidates"][name]["protect"][k]["mean"]
            for env in rows.values()
            for s in env.values()
            for k in seal.PROTECT
        ]
        assert len(protect) == 20
        r = {"protected": all(x is not None and x >= 0 for x in protect)}
        if name == "neutral":
            matches = [
                lo
                for tag, lo in subset
                if tag[1] == "alarm" and tag[3:] == ["neutralOff", "all"]
            ]
            assert len(matches) == 2
            r["alarm"] = None if missing else min(matches) > 0
        else:
            matches = [lo for tag, lo in subset if tag[3:] == ["full", "matchedReturn"]]
            assert len(matches) == 4
            r["recovery"] = None if missing else min(matches) > 0
            if name != "sameOnly":
                assert len(subset) == 32
                r["internalAdvantage"] = (
                    None
                    if missing
                    else min(v for _, v in subset) > 0 and r["protected"]
                )
        result[name] = r
    return result, main, second


def report(items, key, doc):
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {"sha256": seal.sha(path), "publication": arc["publication"]}
    assert len({s["publication"] for s in sources.values()}) == 1
    y, phase = np.concatenate(ys), np.concatenate(phases)
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    rows = {}
    tests, aux = [], []
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k], effects, neutral = evaluate(
            doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j]
        )
        tests.extend(effects)
        aux.extend(neutral)
    decision, primary, secondary = decide(tests, aux, rows)
    return {
        "run": 2739,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decision,
        "primary": primary,
        "secondary": secondary,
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

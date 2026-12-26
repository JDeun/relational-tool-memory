"""R2653–2654. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_online_current_spread_seal as seal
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
                    if v >= 2640:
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
                base = git / f"rtm-spread-review-{v}-{run}"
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
W = frozen.pooling.train.W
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
    result = {}
    primary = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = doc["forecast"][t, :, s]
        alpha = dict(zip(frozen.CANDIDATES, doc["alpha"][t, :, s], strict=True))
        raw = np.einsum("ahpt,p->aht", (p - y[:, None, :]) ** 2, W)
        risk = dict(zip(NAMES, raw, strict=True))
        base, full = (p[NAMES.index(k)] for k in ("none", "full"))
        w = W[None, :, None] * (abs(full - base) > 1e-12)
        assert w.sum() > 0
        rows = {}
        for name in frozen.CANDIDATES:
            gains = {}
            for other in (*frozen.CONTROLS, name + "-fast"):
                gains[other] = {}
                for key in TARGETS:
                    r, values = effect(risk[other] - risk[name], masks[key], sample)
                    gains[other][key] = r
                    if other in PRIMARY:
                        primary.append(
                            (f"{schedule}/{name}/{other}/{key}", r["mean"], values)
                        )
            protection = {
                k: effect(risk["none"] - risk[name], masks[k], sample)[0]
                for k in seal.PROTECT
            }
            rows[name] = {
                "gains": gains,
                "protect": protection,
                "weights": [
                    float(np.average(z, weights=w))
                    for z in np.moveaxis(alpha[name], -1, 0)
                ],
            }
        for key in TARGETS:
            r, values = effect(risk["local"] - risk["full"], masks[key], sample)
            primary.append((f"{schedule}/full/local/{key}", r["mean"], values))
        result[schedule] = {
            "candidates": rows,
            "brier": {k: float(v.mean()) for k, v in risk.items()},
        }
    return result, primary


PRIMARY = ("local", "relationOff", "direct", "full")


def decide(tests, rows):
    labels = [
        f"{env}/{s}/{name}/{other}/{phase}"
        for env in ("usual", "shifted")
        for s in frozen.SCHEDULES
        for name in (*frozen.CANDIDATES, "full")
        for other in (PRIMARY if name != "full" else ("local",))
        for phase in TARGETS
    ]
    assert len(tests) == len(labels) == len(set(labels)) == 136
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
    result = {}
    for name in (*frozen.CANDIDATES, "full"):
        subset = [
            (label.split("/"), r["lower"])
            for label, r in output.items()
            if label.split("/")[2] == name
        ]
        local = [lo for tag, lo in subset if tag[3:] == ["local", "all"]]
        assert len(local) == 4
        r = {"propagation": None if crit is None else min(local) > 0}
        if name != "full":
            rest = [lo for tag, lo in subset if tag[3] != "local"]
            assert len(rest) == 24
            protect = [
                s["candidates"][name]["protect"][k]["mean"]
                for env in rows.values()
                for s in env.values()
                for k in seal.PROTECT
            ]
            assert len(protect) == 20
            r["protected"] = all(x is not None and x >= 0 for x in protect)
            r["internalAdvantage"] = (
                None if crit is None else min(rest) > 0 and r["protected"]
            )
        result[name] = r
    return result, {"critical": crit, "contrasts": output}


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
    tests = []
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k], effects = evaluate(
            doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j]
        )
        tests.extend(effects)
    decision, primary = decide(tests, rows)
    return {
        "run": 2654,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decision,
        "primary": primary,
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

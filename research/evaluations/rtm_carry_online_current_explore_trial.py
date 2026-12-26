"""R2250. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_transfer as old
import rtm_carry_online_current_explore_seal as seal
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
                    if v >= 2240:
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
                base = git / f"rtm-verified-exploration-{v}-{run}"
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


def gates(rows, protect):
    def passes(values, fn):
        return None if any(v["n"] == 0 for v in values) else all(fn(v) for v in values)

    return {
        "primary": passes(
            [rows[k][group] for k in seal.MAIN for group in ("all", "matchedReturn")],
            lambda v: v["bounds"][0] > 0,
        ),
        "additional": passes(
            [r["all"] for k, r in rows.items() if k not in (*seal.MAIN, "none")],
            lambda v: v["bounds"][0] > 0,
        ),
        "protected": passes(
            [protect[k] for k in seal.PROTECT], lambda v: v["mean"] >= 0
        ),
    }


def decide(rows):
    def decision(keys):
        tests = [row["gates"][k] for row in rows.values() for k in keys]
        return None if None in tests else all(tests)

    return {
        "replicated": decision(("primary",)),
        "specific": decision(("primary", "additional", "protected")),
    }


def behavior(data, w):
    p = data["forecast"]
    s = np.tanh(data["score"])
    possible = data["use"] & (abs(p[1] - p[-1]) > 1e-12)

    def frac(x, d):
        mass = float((d @ w).sum())
        return float((x @ w).sum() / mass) if mass else None

    result = {}
    for key, threshold in (("nonzero", 1e-12), ("visible", 0.01)):
        up = (s > threshold) & possible
        down = (s < -threshold) & possible
        result[key] = {
            "up": frac(up.sum(-1), possible.sum(-1)),
            "down": frac(down.sum(-1), possible.sum(-1)),
            "switch": frac(up.any(-1) & down.any(-1), possible.any(-1)),
        }
    requested = data["choices"] >= 0
    received = requested & (data["start"] < 62)
    result.update(
        histories=int(possible.any((1, 2)).sum()),
        received=frac(received, requested),
        corrected=frac(received & data["wrong"], received),
    )
    return result


def envelope(candidate, reference, mask, w):
    # The same unknown binary label applies across all delivery paths.
    delta = reference - candidate
    a = np.einsum("hpt,p->ht", delta * (reference + candidate), w)
    b = a - 2 * np.einsum("hpt,p->ht", delta, w)
    active = mask & (np.maximum(abs(a), abs(b)) > 1e-12)
    return {
        "histories": int(mask.any(-1).sum()),
        "activeHistories": int(active.any(-1).sum()),
        "activeRequests": int(active.sum()),
        "range": [float(v[mask].mean()) for v in (np.minimum(a, b), np.maximum(a, b))]
        if mask.any()
        else None,
    }


def evaluate(data, y, phase, matched, novel, seed):
    names = seal.frozen.NAMES
    assert names[0] == "internal" and names[-1] == "none"
    w = seal.frozen.scalar.WEIGHT
    p = data["forecast"]
    assert p.shape == (len(names), 128, 9, 64)
    loss = (p - y[:, None, :]) ** 2
    risk = np.einsum("ahpt,p->aht", loss, w)
    start = data["start"]
    assert start.shape == (128, 9)
    used = start[..., None] == np.arange(64)
    cost = seal.PRICE * np.einsum("hpt,p->ht", used, w)
    paid = risk.copy()
    paid[:-1] += cost
    sample = draws(seed)
    masks = {
        k: phase == i
        for i, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1)
    }
    masks["novel"] = np.broadcast_to(novel[:, None], y.shape)
    all_rows = np.ones_like(y, bool)
    restore = masks["returnedRule"] & matched[:, None]

    def compare(a, b, mask):
        return old.effect(a - b, mask, sample)

    rows = {
        name: {
            "all": compare(risk[j], risk[0], all_rows),
            "matchedReturn": compare(risk[j], risk[0], restore),
        }
        for j, name in enumerate(names)
        if j
    }
    for k in seal.MAIN:
        for key, m in (("all", all_rows), ("matchedReturn", restore)):
            r = rows[k][key]
            r["envelope"] = envelope(p[0], p[names.index(k)], m, w)
            if r["n"]:
                lo, hi = r["envelope"]["range"]
                assert lo - 1e-13 <= r["mean"] <= hi + 1e-13
    protect = {k: compare(risk[-1], risk[0], masks[k]) for k in seal.PROTECT}
    return {
        "primary": rows,
        "protected": protect,
        "gates": gates(rows, protect),
        "brier": dict(zip(names, risk.mean((1, 2)).tolist(), strict=True)),
        "charged": dict(zip(names, paid.mean((1, 2)).tolist(), strict=True)),
        "netOverNone": compare(paid[-1], paid[0], all_rows),
        "requested": float(((data["choices"] >= 0) @ w).mean()),
        "behavior": behavior(data, w),
        "allReturn": compare(risk[1], risk[0], masks["returnedRule"]),
    }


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
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        data = {
            "forecast": doc["forecast"][:, s],
            **{
                name: doc[name][s]
                for name in ("choices", "start", "score", "use", "wrong")
            },
        }
        data["flips"] = doc["flips"][s]
        rows[k] = evaluate(data, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j])
    return {
        "run": 2250,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decide(rows),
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

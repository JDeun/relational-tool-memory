"""R2178. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_transfer as old
import rtm_carry_online_current_anchor_gap as gap
import rtm_carry_online_current_prospective_seal as seal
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
                    if v >= 2168:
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
                base = git / f"rtm-verified-trust-{v}-{run}"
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


def decide(rows):
    return {
        "confirmation": all(
            r["confirmation"]["relationOff"]["bounds"][0] > 0 for r in rows.values()
        ),
        "internal": all(all(r["gates"].values()) for r in rows.values()),
        "decomposition": all(
            r["gap"]["brier"]["mean"] > 0 and r["gap"]["aboveHalf"]["mean"] >= 0
            for r in rows.values()
        ),
    }


def evaluate(data, y, phase, matched, novel, seed):
    names = seal.frozen.NAMES
    weights = gap.review.select.WEIGHT
    forecasts = data["forecast"]
    start = data["start"]
    choices = data["choices"]
    assert forecasts.shape == (11, 128, 9, 64) and start.shape == choices.shape == (
        8,
        128,
        9,
    )
    loss = (forecasts - y[:, None, :]) ** 2
    raw = np.einsum("ahpt,p->aht", loss, weights)
    price = gap.review.PRICE
    paid = raw[:8] + price * np.einsum(
        "ahpt,p->aht", start[..., None] == np.arange(64), weights
    )
    draws_by_history = draws(seed)
    full = np.ones_like(y, bool)
    masks = {
        k: phase == i
        for i, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1)
    }
    masks["novel"] = full & novel[:, None]

    def effect(diff, mask=full):
        return old.effect(diff, mask, draws_by_history)

    confirmation = {
        k: effect(raw[names.index(k + "_wrongOnly")] - raw[names.index(k)])
        for k in seal.frozen.PAIRS
    }
    net = {
        k: effect(paid[i] - paid[0]) for i, k in enumerate(seal.frozen.POLICIES) if i
    }
    none = names.index("none")
    protect = {k: effect(raw[none] - raw[0], m) for k, m in masks.items()}
    by_match = {
        k: effect(raw[none] - raw[0], m & matched[:, None]) for k, m in masks.items()
    }
    changed = float(
        ((choices[0] != choices[names.index("relationOff")]) @ weights).mean()
    )
    calls = ((choices >= 0) @ weights).mean(1)

    # Compare the R2160 internal and error policy on each policy's own decisions.
    def parts(k):
        i = names.index(k)
        return gap.split(loss[none] - loss[i], choices[i], start[i], data["flips"])

    a, b = parts("relationOff"), parts("previous")
    delta = {k: a[k] - b[k] for k in a}
    delta["aboveHalf"] = delta["confirmed"] - 0.5 * delta["brier"]
    np.testing.assert_allclose(
        delta["net"],
        paid[names.index("previous")] - paid[names.index("relationOff")],
        rtol=0,
        atol=1e-14,
    )
    checks = {
        "positive": all(v["bounds"][0] > 0 for v in net.values()),
        "changed": changed >= 0.01,
        "protected": all(v["n"] > 0 and v["mean"] >= 0 for v in protect.values()),
    }
    return {
        "confirmation": confirmation,
        "net": net,
        "protected": protect,
        "matchedSubset": by_match,
        "changed": changed,
        "gates": checks,
        "cost": price,
        "gap": {k: effect(d) for k, d in delta.items()},
        "calls": dict(zip(names[:8], calls.tolist(), strict=True)),
        "brier": dict(zip(names, raw.mean((1, 2)).tolist(), strict=True)),
        "charged": dict(zip(names[:8], paid.mean((1, 2)).tolist(), strict=True)),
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
        data = {name: doc[name][:, s] for name in ("forecast", "choices", "start")}
        data["flips"] = doc["flips"][s]
        rows[k] = evaluate(data, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j])
    return {
        "run": 2178,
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

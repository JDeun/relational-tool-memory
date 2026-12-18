"""R2115. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_transfer as old
import rtm_carry_online_seal as seal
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
                    if v >= 2105:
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
                base = git / f"rtm-recovery-online-{v}-{run}"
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


def decide(rows):
    if min(x["histories"] for x in rows.values()) < 24:
        return "insufficient"
    if all(
        r["primary"][k]["bounds"][0] > 0
        for r in rows.values()
        for k in ("internalOverOff", "ordinalOverInternal")
    ):
        return "replicated"
    return "not_replicated"


def evaluate(risk, matched, phase, novel, seed):
    names = seal.frozen.NAMES
    assert risk.shape == (len(names), 128, 64)
    draws = old.draws(seed)
    full = np.ones_like(phase, bool)
    masks = {
        k: matched[:, None] & (phase == j)
        for j, k in enumerate(("change", "fault", "returnedRule", "returnedFault"), 1)
    }
    masks["novel"] = full & novel[:, None]
    masks["recovered"] = masks["returnedRule"] | masks["returnedFault"]
    masks["all"] = full

    def effect(a, b, k):
        return old.effect(risk[names.index(b)] - risk[names.index(a)], masks[k], draws)

    gains = {
        name: {k: effect("internal", name, k) for k in masks}
        for name in seal.frozen.conditional.NAMES[1:]
    }
    required = [c["recovered"] for c in gains.values()]
    gates = {
        "margin": all(r["n"] and r["mean"] >= 0.0005 for r in required),
        "positive": all(r["n"] and r["bounds"][0] > 0 for r in required),
        "overall": all(
            gains[k]["all"]["mean"] >= -0.0005 for k in ("restore", "exact")
        ),
        "protected": all(
            gains["restore"][k]["n"] and gains["restore"][k]["mean"] >= 0
            for k in ("change", "fault", "returnedRule", "returnedFault", "novel")
        ),
        "baseProtection": all(
            gains["base"][k]["n"] and gains["base"][k]["mean"] >= 0
            for k in ("change", "fault")
        ),
    }
    primary = {
        "internalOverOff": effect("small_internal", "small_off", "recovered"),
        "ordinalOverInternal": effect("ordinal", "small_internal", "recovered"),
    }
    aux = {}
    for variant in seal.frozen.AUX:
        aux[variant] = {
            other: {k: effect(variant + "_internal", control, k) for k in masks}
            for other, control in (
                ("off", variant + "_off"),
                ("latest", variant + "_latest"),
                ("mlp", "base"),
            )
        }
    return {
        "gates": gates,
        "pass": all(gates.values()),
        "primary": primary,
        "histories": int(masks["recovered"].any(1).sum()),
        "gain": gains,
        "auxiliary": aux,
        "brier": dict(zip(names, risk.mean((1, 2)).tolist(), strict=True)),
    }


def report(items, key, forecast):
    sources, ys, phases = {}, [], []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        arc = panel.b.fresh.read(path)
        y, phase = decode(item, arc, key)
        ys.append(y)
        phases.append(phase)
        sources[str(v)] = {"sha256": seal.sha(path), "publication": arc["publication"]}
    assert len({r["publication"] for r in sources.values()}) == 1
    y, phase = np.concatenate(ys), np.concatenate(phases)
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    w = seal.frozen.inputs.timeline.old.data.WEIGHT
    np.testing.assert_array_equal(w, [0.5] + [1 / 16] * 8)
    risk = np.einsum("ahpt,p->aht", (forecast - y[:, None, :]) ** 2, w)
    rows = {}
    for j, k in enumerate(("usual", "shifted")):
        s = slice(128 * j, 128 * (j + 1))
        rows[k] = evaluate(risk[:, s], matched[s], phase[s], novel[s], seal.SEEDS[j])
    return {
        "run": 2115,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "primary": decide(rows),
        "pass": all(r["pass"] for r in rows.values()),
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

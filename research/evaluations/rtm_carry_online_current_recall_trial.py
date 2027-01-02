"""R2396–2397. Obtain signed local outcomes only after publishing all predictions."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import rtm_carry_delivery_transfer as old
import rtm_carry_online_current_recall_seal as seal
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
                    if v >= 2386:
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
                base = git / f"rtm-recall-review-{v}-{run}"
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
W = frozen.study.test.W
TARGETS = ("all", "matchedReturn")


def gates(rows, protect, ablation):
    if any(v["mean"] is None for v in protect.values()) or any(
        not r[k]["n"] for r in rows.values() for k in TARGETS
    ):
        return None
    return bool(
        rows[ablation]["changed"] >= 0.01
        and min(v["mean"] for v in protect.values()) >= 0
        and min(r[k]["bounds"][0] for r in rows.values() for k in TARGETS) > 0
    )


def paired(diff, masks, sample):
    return {k: old.effect(diff, masks[k], sample) for k in TARGETS}


def above(row, targets):
    if any(not row[k]["n"] for k in targets):
        return None
    return all(row[k]["bounds"][0] > 0 for k in targets)


def evaluate(doc, s, y, phase, matched, novel, seed):
    assert y.shape == phase.shape == (128, 64)
    sample = draws(seed)
    masks = {
        "all": np.ones_like(y, bool),
        "change": phase == 1,
        "fault": phase == 2,
        "matchedReturn": (phase == 3) & matched[:, None],
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], y.shape),
    }
    base = np.einsum("hpt,p->ht", (doc["base"][s] - y[:, None, :]) ** 2, W)
    result = {}
    for t, schedule in enumerate(frozen.SCHEDULES):
        pred = doc["forecast"][t, :, s]
        choices = doc["choices"][t, :, s]
        stop = doc["stop"][t, s]
        assert pred.shape == (len(NAMES), 128, 9, 64)
        assert ((0 <= choices) & (choices <= stop) & (stop < 4)).all()
        risk = np.einsum("ahpt,p->aht", (pred - y[:, None, :]) ** 2, W)
        scores = dict(zip(NAMES, risk, strict=True))
        idx = NAMES.index("internal")
        rows = {}
        earlier = {}
        for j, k in enumerate(NAMES):
            earlier[k] = float(((choices[j] < stop) @ W).mean())
            if k == "internal":
                continue
            delta = risk[j] - risk[idx]
            change = choices[j] != choices[idx]
            np.testing.assert_array_equal(pred[idx][~change], pred[j][~change])
            np.testing.assert_array_equal(delta[~change.any(-1)], 0)
            row = paired(delta, masks, sample)
            row["changed"] = float((change @ W).mean())
            row["changedHistories"] = int(change.any(-1).sum())
            row["contributingReturnHistories"] = int(
                ((delta * masks["matchedReturn"]).sum(-1) != 0).sum()
            )
            rows[k] = row
        protect = {
            k: old.effect(base - risk[idx], masks[k], sample) for k in seal.PROTECT
        }
        result[schedule] = {
            "specific": gates(rows, protect, "updated"),
            "protected": protect,
            "gains": rows,
            "earlier": earlier,
            "brier": {k: float(v.mean()) for k, v in {**scores, "none": base}.items()},
            "updateOverReceipt": paired(
                scores["receipt"] - scores["updated"], masks, sample
            ),
        }
        other = doc["compact"][t, s]
        changed = choices[idx] != doc["compact_choice"][t, s]
        np.testing.assert_array_equal(pred[idx][~changed], other[~changed])
        reduced = np.einsum("hpt,p->ht", (other - y[:, None, :]) ** 2, W)
        secondary = paired(reduced - risk[idx], masks, sample)
        secondary["changed"] = float((changed @ W).mean())
        result[schedule]["overCompact"] = secondary
    return result


def both(seq):
    values = list(seq)
    return None if None in values else all(values)


def decide(rows):
    return {
        "fourthOverUpdated": both(
            above(r["fourth"]["gains"]["updated"], ("all",)) for r in rows.values()
        ),
        "alarmUpdatedOverReceipt": both(
            above(r["alarm"]["updateOverReceipt"], TARGETS) for r in rows.values()
        ),
        "averageAlarmUpdateGain": float(
            np.mean(
                [r["alarm"]["updateOverReceipt"]["all"]["mean"] for r in rows.values()]
            )
        ),
        "specific": {
            k: both(r[k]["specific"] for r in rows.values()) for k in frozen.SCHEDULES
        },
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
        rows[k] = evaluate(doc, s, y[s], phase[s], matched[s], novel[s], seal.SEEDS[j])
    return {
        "run": 2397,
        "seal": key,
        "sources": sources,
        "requests": 16384,
        "rows": rows,
        "decision": decide(rows),
        "nonlinear": {
            schedule: both(
                above(row[schedule]["overCompact"], TARGETS) for row in rows.values()
            )
            for schedule in frozen.SCHEDULES
        },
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

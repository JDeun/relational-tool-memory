"""R3658, R3663. Reproduce old rows, quadratic losses and all paired contrasts."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_component_score as component
import rtm_carry_online_budget_replication_trial as trial
import rtm_carry_online_budget_trial_checks as previous
import torch

seal = trial.seal
ROOT = seal.panels.ROOT
PATH = ROOT / "rtm-autoresearch-3664-replication.json"


def independent(doc, y, masks):
    rows = {}
    columns = [[], []]
    error = []
    for t, s in enumerate(seal.SCHEDULES):
        p = doc["one"][t]
        q = doc["two"][t]
        ab = doc["ab"][t]
        delta = q - ab
        # Direct definition of the four timed cells, independent of the fit code.
        conflict = (
            (((p < ab) & (q < ab)) | ((p > ab) & (q > ab)))
            & (abs(ab - p) > 1e-12)
            & (abs(delta) > 1e-12)
        )
        after = np.arange(64) >= doc["steps"][:, 6, None, None]
        rates = json.loads(seal.train.calibration.PATH.read_text())["rates"]["observed"]
        common = np.where(
            after,
            np.where(conflict, rates[2], rates[3]),
            np.where(conflict, rates[0], rates[1]),
        )
        constant = [
            common,
            np.ones_like(q),
            np.zeros_like(q),
            (~conflict).astype(float),
        ]
        b = 2 * (y[:, None] - ab) * delta
        a = delta**2
        offset = (ab - p) * (2 * y[:, None] - ab - p)
        gains = np.zeros((12, 256, 9, 64))
        for live, key in ((~after, "initial"), (after, "last")):
            x = doc[key][:, :, t]
            gains[:7] += live * (
                offset + b * x.mean(0)[..., None] - a * (x * x).mean(0)[..., None]
            )
        for j, ratio in enumerate(constant, 7):
            gains[j] = offset + ratio * (b - a * ratio)
        for j, env in enumerate(("usual", "shifted")):
            sl = slice(128 * j, 128 * j + 128)
            tag = f"{env}/{s}"
            value = np.einsum("mhpt,hp->mht", gains[:, sl], doc["prob"][t, sl])
            for part, flag in masks.items():
                rows[tag + "/" + part] = value[:, flag[sl]].mean(-1)
            raw = []
            for h in range(sl.start, sl.stop, 32):
                block = slice(h, h + 32)
                raw.append(
                    previous.pairs(doc["error"][t, block], gains[:, block].mean(-1))
                )
            jack = np.concatenate(raw)
            error.append(abs(jack.mean(0) - rows[tag + "/all"]).max())
            columns[j].append(jack[:, :1] - jack[:, 1:])
    assert max(error) < 1e-15
    return rows, np.stack([np.column_stack(z) for z in columns])


def compare_panels(doc, y, masks, result):
    rows, x = independent(doc, y, masks)
    errors = []
    for key, v in rows.items():
        row = result[key]
        errors.append(abs(v - [row["mean"][m] for m in seal.NAMES]).max())
    assert len(errors) == 24 and max(errors) < 1e-15
    return x


def bootstrap(values, report):
    labels = []
    points = []
    draws = []
    for j, env in enumerate(("usual", "shifted")):
        groups = np.concatenate([x[j] for x in values]).reshape(16, 32, 22)
        rng = np.random.default_rng(seal.SEEDS[j])
        count = rng.multinomial(32, np.ones(32) / 32, (20000, 16))
        draws.append(sum(count[:, k] @ block for k, block in enumerate(groups)) / 512)
        points.extend(groups.mean((0, 1)))
        labels.extend(
            f"{env}/{s}/{name}" for s in seal.SCHEDULES for name in seal.NAMES[1:]
        )
    estimates = np.array(points)
    z = np.column_stack(draws)
    sd = z.std(0, ddof=1)
    assert len(labels) == 44 and z.shape == (20000, 44)
    actual = [report["tests"][label] for label in labels]
    np.testing.assert_allclose(
        estimates, [v["mean"] for v in actual], rtol=0, atol=1e-15
    )
    np.testing.assert_allclose(sd, [v["se"] for v in actual], rtol=0, atol=1e-15)
    if not (sd > 0).all():
        assert report["critical"] is None and not report["pass"]
        return
    cutoff = np.percentile(np.max((z - estimates) / sd, axis=1), 95)
    lower = estimates - cutoff * sd
    np.testing.assert_allclose(lower, [v["lower"] for v in actual], rtol=0, atol=1e-14)
    assert int((lower > 0).sum()) == report["positive"]
    guards = []
    for tag, row in report["rows"].items():
        for name in seal.NAMES:
            avg = sum(p[tag]["mean"][name] for p in report["panels"]) / 4
            assert abs(avg - row[name]) < 1e-15
        if not tag.endswith("/all"):
            guards.append(row["internal"] >= 0)
    assert len(guards) == 20 and sum(guards) == report["protected"]
    assert report["pass"] == bool(all(guards) and min(lower) > 0)


def historical():
    inputs, values, _ = component.predictions()
    initial, last = component.stages(inputs, values, 3456)
    p = list(component.prior.panels())[-1]
    masks = list(component.study.old.metadata())[-1][2]
    n, one, two, w, y, step, *_ = p
    assert n == 3456
    ab = component.study.cross_predictions(2)[0]
    with np.load(seal.predict.old.data.PATH) as f, np.load(seal.predict.old.PATH) as z:
        doc = {
            "initial": initial,
            "last": last,
            "one": one,
            "two": two,
            "prob": w,
            "ab": ab,
            "error": z["grid"][..., 5, 0],
            "steps": f["steps"],
            "flips": f["flips"],
        }
    old_w = seal.old.allocation(doc["error"])
    np.testing.assert_array_equal(old_w, w)
    assert old_w.shape == (2, 256, 9)
    np.testing.assert_array_equal(step, doc["steps"][:, 6])
    checks = seal.commitment(doc)
    rows, jack = trial.panel_scores(doc, y, masks)
    audit = compare_panels(doc, y, masks, rows)
    np.testing.assert_allclose(jack, audit, atol=1e-15, rtol=0)
    history = json.loads(
        (ROOT / "rtm-autoresearch-3608-component-score.json").read_text()
    )
    factor = json.loads((ROOT / "rtm-autoresearch-3552-factor-score.json").read_text())
    conflict = json.loads((ROOT / "rtm-autoresearch-3568-conflict.json").read_text())
    errors = []
    for k, row in rows.items():
        expected = (
            history["trials"]["3456"]["rows"][k]
            + factor["trials"]["3456"]["rows"][k][:2]
            + [conflict["trials"]["3456"]["rows"][k][1][6], 0.0]
        )
        errors.extend(abs(np.array([row["mean"][m] for m in seal.NAMES]) - expected))
    assert len(errors) == 288 and max(errors) < 1e-15
    # Repeat only to exercise the 16-stratum computation. No new evidence.
    mock = trial.aggregate([(rows, jack)] * 4)
    bootstrap([audit] * 4, mock)
    print("R3456", len(errors), max(errors), "prefix", checks["prefixMax"], flush=True)
    return doc, y


def actual():
    entries, key, docs = seal.load()
    head, sources, panels = trial.outcomes(entries, key)
    report = json.loads(PATH.read_text())
    assert report["seal"] == key and report["publication"] == head
    assert report["sources"] == {str(k): v for k, v in sources.items()}
    blocks = [
        compare_panels(doc, y, masks, p)
        for doc, (y, masks), p in zip(docs, panels, report["panels"], strict=True)
    ]
    bootstrap(blocks, report)
    print("verified 4 panels, 1152 scores and 44 paired comparisons")


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--actual", action="store_true")
    args = p.parse_args()
    if args.actual:
        actual()
    else:
        historical()

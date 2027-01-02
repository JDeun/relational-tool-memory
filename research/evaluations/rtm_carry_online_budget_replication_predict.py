"""R3649–3656. Produce frozen cause-specific predictions without outcome packets."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_component as train
import rtm_carry_online_budget_prospective as old
import rtm_carry_online_budget_replication_inputs as inputs
import torch

factor = train.factor
model = train.model
sha = model.sha
NAMES = (*train.NAMES, "hidden")
ROOT = factor.ROOT
LOCKS = (
    "e9c23d10ef3fc35fd18f5a56a24eb329da12524091e4483f8cc30951fd23cf43",
    "2befd3d9b4ec469a083113c12a7d87b29bb10568c887dcb2b3374a767350a701",
    "04f9c0d640dcdc3e4c98f69aeb29c0532ada718f8e609207055eb533bb3d7263",
    "797f7be8ca5fb1bac3637917c9b867f62b27b73dc864a8f8220fa7149b558419",
    "528e2db293a262f9eb656fad3c1f2200360d239dae1bc12cabada8702e125119",
)
CALIBRATION = "a914635498774728d2f5b3c53f4ccd2b4cd9c5b6bf0141abbc5cbf634070f011"


def crossed(i):
    return ROOT / f"rtm-autoresearch-{3649 + i}-replication-cross.npz"


def output(i):
    return ROOT / f"rtm-autoresearch-{3653 + i}-replication-scores.npz"


def weights():
    files = [train.output(s) for s in train.SEEDS]
    assert tuple(sha(p) for p in files) == LOCKS
    assert sha(train.calibration.PATH) == CALIBRATION
    return files


def compact(d, doc, ab):
    first, last, use = old.inputs(d, doc)
    data = {}
    rows = []
    for stage, raw, t in zip(
        ("initial", "refresh"),
        (first, last),
        (d["steps"][:, 5] + 2, d["steps"][:, 6]),
        strict=True,
    ):
        start = np.take_along_axis(ab, t[None, :, None, None], axis=-1)[..., 0]
        x = raw.copy()
        x[..., 1, 4] = start - x[..., 1, 2]
        if stage == "refresh":
            x = x[:, use]
        rows.append(x.reshape(-1, 16))
    table, idx = np.unique(np.concatenate(rows), axis=0, return_inverse=True)
    data["x"] = table
    data["use"] = use
    for name, x, j in zip(
        ("initial", "refresh"), rows, np.split(idx.ravel(), [len(rows[0])]), strict=True
    ):
        np.testing.assert_array_equal(table[j], x)
        data[name + "_index"] = j
    return data


def expand(z):
    rates = 1 / (1 + 0.25 * np.exp(-2 * z["scores"]))
    assert rates.shape == (5, 7, len(z["x"])) and (rates[:, 5] == 0.8).all()
    first = rates[:, :, z["initial_index"]].reshape(5, 7, 2, 256, 9)
    last = first.copy()
    last[:, :, :, z["use"]] = rates[:, :, z["refresh_index"]].reshape(5, 7, 2, -1, 9)
    return first, last


@torch.no_grad()
def apply(reader, x, path, h):
    saved = {}
    with np.load(path) as w:
        for k in train.fit.base.FIT:
            saved["w_" + k] = w["w_" + k]
    timing = {"read": {}}
    train.fit.base.predict(reader, saved, x, timing)
    check = {**saved, **{"test_" + k: saved[k] for k in train.NAMES}}
    train.study.prior.cause.checks.validate_readers(
        check, "test", x.reshape(-1, 16).numpy(), h
    )
    hidden = x.clone()
    hidden[:, 1, 4] = 0
    weight = torch.from_numpy(saved["w_internal"])
    audit = model.audit(reader, hidden[:: len(hidden) // 16], weight)
    start = perf_counter()
    saved["hidden"] = torch.cat(
        [model.read(reader, b, weight, "internal") for b in hidden.split(256)]
    ).numpy()
    timing["read"]["hidden"] = perf_counter() - start
    checks = np.stack([saved["audit"], audit])
    scores = np.stack([saved[k] for k in NAMES])
    assert checks.max() < 1e-8 and np.isfinite(scores).all() and not scores[5].any()
    return scores, checks, timing["read"]


def previous_hash(doc):
    state = hashlib.sha256()
    for k in ("first", "one", "pairs"):
        state.update(doc[k].tobytes())
    return state.hexdigest()


@torch.no_grad()
def run(checkpoint, i):
    dest = output(i)
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    paths = weights()
    panel = inputs.panels.panel(i)
    with np.load(inputs.path(i)) as f:
        inputs.verify(i, f)
        d = dict(f)
    t = perf_counter()
    with torch.enable_grad():
        reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(train.fit.base.rank.PATH) as rank:
        np.testing.assert_array_equal(reader.h[False].numpy(), rank["h"])
        assert reader.scale[False] == float(rank["scale"])
        h = rank["h"][3] / rank["scale"]
    trigger = old.old.old.prior
    trigger.check()
    (w,) = trigger.alarm.weights()
    assert reader.scale[False] == float(w["scale"])
    prompt = torch.from_numpy(d["x"][:, :, :4].reshape(-1, 2, 8))
    weight = torch.from_numpy(w["internal"])
    audit = model.audit(reader, prompt[::576], weight)
    assert audit.max() < 1e-8
    timing = {"setup": perf_counter() - t}
    t = perf_counter()
    alarm = torch.cat(
        [
            trigger.alarm.fit.scores(reader, b, "internal", weight)
            for b in prompt.split(256)
        ]
    )
    timing["alarm"] = perf_counter() - t
    t = perf_counter()
    doc = old.old.prepare(d, alarm.reshape(256, 9, 4).numpy(), panel)
    timing["common"] = perf_counter() - t
    t = perf_counter()
    key = previous_hash(doc)
    lock = sha(inputs.path(i))
    if not crossed(i).exists():
        factor.reconstruct(
            3649 + i,
            panel,
            lock,
            key,
            d["steps"],
            d["flips"],
            doc["first"],
            doc["one"],
            doc["pairs"][..., 5, :],
            crossed(i),
        )
    with np.load(crossed(i)) as f:
        assert (
            int(f["trial"]) == 3649 + i
            and str(f["source"]) == lock
            and str(f["predictions"]) == key
        )
        assert float(f["error"]) < 1e-10
        ab = f["cross"][0]
    timing["factor"] = perf_counter() - t
    features = compact(d, doc, ab)
    x = torch.from_numpy(features["x"].reshape(-1, 2, 8))
    scores, audits, times = zip(*(apply(reader, x, p, h) for p in paths), strict=True)
    timing["read"] = times
    assert torch.equal(before, reader.base.net.ordinary())
    doc.update(features)
    doc.update(
        input=np.array(lock),
        weights=np.array(LOCKS),
        seeds=np.array(train.SEEDS),
        ordinary=np.array([6, 0]),
        audit=np.stack(audits),
        alarmAudit=audit,
        scores=np.stack(scores),
        crossed=np.array(sha(crossed(i))),
    )
    expand(doc)
    model.save(dest, doc)
    with dest.with_suffix(".json").open("x") as f:
        print(json.dumps(timing, sort_keys=True, indent=2, allow_nan=False), file=f)


def check():
    # The previous development panel is a known-answer check, never a new trial.
    weights()
    with (
        np.load(old.data.PATH) as d,
        np.load(old.PATH) as doc,
        np.load(factor.output(2)) as z,
    ):
        rows = compact(d, doc, z["cross"][0])
    with np.load(train.PATH) as f:
        np.testing.assert_array_equal(rows["use"], f["3456_refresh_use"])
        for stage in ("initial", "refresh"):
            k = stage + "_index"
            np.testing.assert_array_equal(rows["x"][rows[k]], f["x"][f["3456_" + k]])
    print("R3456 both reads", len(rows["x"]))


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--panel", type=int, choices=range(4))
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.panel is None:
        check()
    else:
        assert args.model is not None
        run(args.model, args.panel)

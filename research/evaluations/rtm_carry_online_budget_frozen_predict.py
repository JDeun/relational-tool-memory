"""R4105-4112. Freeze cause forecasts and both Qwen trust readers before outcomes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_frozen_inputs as inputs
import rtm_carry_online_budget_learn_sign as sign
import rtm_carry_online_budget_replication_predict as common
import torch

dual = sign.dual
model = dual.model
sha = model.sha
ROOT = inputs.panels.ROOT
NORMAL = ROOT / "rtm-autoresearch-4105-normalization.npz"
NORMAL_LOCK = "5c84d1cdd24e6f1737dff5a32ab5c2fe6454d285d303cf7f55ff76a9757d3184"
MODELS = (sign.both.prior, sign)
SOURCES = (
    (
        "3944-centered-score",
        "960aae8605df23942f9f5d5aeeacec102c0732c55d35e8f7aa611b511719f6c3",
    ),
    (
        "4052-learn-sign",
        "b92ee4e55190df4e24c7ef1ee1538c21284db744013bfab24c47de101b0e79d5",
    ),
)


def crossed(i):
    return ROOT / f"rtm-autoresearch-{4105 + i}-frozen-cross.npz"


def output(i):
    return ROOT / f"rtm-autoresearch-{4109 + i}-frozen-scores.npz"


def locks():
    result = []
    for training, (name, lock) in zip(MODELS, SOURCES, strict=True):
        src = ROOT / f"rtm-autoresearch-{name}.json"
        assert sha(src) == lock
        hashes = [sha(training.output(s)) for s in dual.train.SEEDS]
        assert json.loads(src.read_text())["weights"] == hashes
        result.append(hashes)
    return np.array(result)


def transform(x, data):
    a = dual.train.transform(x.reshape(-1, 2, 8), data["mu"], data["scale"])
    b = sign.both.normalize(a, data["requestMean"], data["requestScale"])
    assert np.isfinite(a).all() and np.isfinite(b).all()
    return np.stack([a, b])


def prepare():
    # The two sets of normalization constants are recovered only from training.
    (raw, keep, _, _), _ = dual.base.training()
    live = raw.numpy()[keep.numpy()].reshape(-1, 2, 8)
    assert live.shape == (32742, 2, 8)
    data = {
        "mu": live[:, 1].mean(0),
        "scale": live[:, 1].std(0).clip(min=0.05),
        "requestMean": live[:, 0].mean(0),
        "requestScale": live[:, 0].std(0).clip(min=0.05),
        "weights": locks(),
    }
    with (
        np.load(common.old.data.PATH) as d,
        np.load(common.old.PATH) as f,
        np.load(common.factor.output(2)) as z,
    ):
        rows = common.compact(d, f, z["cross"][0])
    new = transform(rows["x"], data)
    for j, training in enumerate(MODELS):
        batch, origins, ref = training.prepare()
        np.testing.assert_array_equal(rows["use"], ref["3456_refresh_use"])
        for stage in ("initial", "refresh"):
            key = stage + "_index"
            np.testing.assert_array_equal(
                new[j, rows[key]].reshape(-1, 16), ref["x"][ref["3456_" + key]]
            )
        for seed in dual.train.SEEDS:
            with np.load(training.output(seed)) as z:
                np.testing.assert_array_equal(z["batch"], dual.base.batch_key(batch))
                np.testing.assert_array_equal(z["training"], origins)
    model.save(NORMAL, data)
    print("R3456 all positions", len(rows["x"]), flush=True)


def check_scores(scores, flags, x, h):
    assert scores.shape == (2, 5, 6, len(x[0]), 2) and flags.max() < 1e-8
    for j, training in enumerate(MODELS):
        for k, seed in enumerate(dual.train.SEEDS):
            with np.load(training.output(seed)) as src:
                weights = {"w_" + kind: src["w_" + kind] for kind in dual.fit.base.FIT}
            dual.verify(dict(weights, scores=scores[j, k]), x[j].reshape(-1, 16), h)


@torch.no_grad()
def run(i, checkpoint):
    dest = output(i)
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    assert sha(NORMAL) == NORMAL_LOCK
    with np.load(NORMAL) as f:
        data = dict(f)
    np.testing.assert_array_equal(data["weights"], locks())
    panel = inputs.panels.panel(i)
    with np.load(inputs.path(i)) as f:
        d = dict(f)
    inputs.verify(i, d)
    t = perf_counter()
    with torch.enable_grad():
        reader = model.net.Reader(checkpoint)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(dual.fit.base.rank.PATH) as rank:
        np.testing.assert_array_equal(reader.h[False].numpy(), rank["h"])
        assert reader.scale[False] == float(rank["scale"])
        h = rank["h"] / rank["scale"]
    trigger = common.old.old.old.prior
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
    doc = common.old.old.prepare(d, alarm.reshape(256, 9, 4).numpy(), panel)
    timing["common"] = perf_counter() - t
    t = perf_counter()
    key = common.previous_hash(doc)
    source = sha(inputs.path(i))
    if not crossed(i).exists():
        common.factor.reconstruct(
            4105 + i,
            panel,
            source,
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
            int(f["trial"]) == 4105 + i
            and str(f["source"]) == source
            and str(f["predictions"]) == key
        )
        assert float(f["error"]) < 1e-10
        ab = f["cross"][0]
    timing["factor"] = perf_counter() - t
    features = common.compact(d, doc, ab)
    x = transform(features["x"], data)
    scores = []
    checks = []
    times = []
    for j, training in enumerate(MODELS):
        for seed in dual.train.SEEDS:
            with np.load(training.output(seed)) as f:
                pred = {"w_" + kind: f["w_" + kind] for kind in dual.fit.base.FIT}
            clock = {"read": {}}
            dual.predict(reader, torch.from_numpy(x[j]), pred, clock)
            scores.append(pred["scores"])
            checks.append(pred["audit"])
            times.append(clock["read"])
            print(i, j, seed, clock["read"]["internal"], flush=True)
    timing["read"] = times
    scores = np.stack(scores).reshape(2, 5, 6, len(features["x"]), 2)
    flags = np.stack(checks)
    check_scores(scores, flags, x, h)
    assert torch.equal(before, reader.base.net.ordinary())
    doc.update(features)
    doc.update(
        input=np.array(source),
        weights=data["weights"],
        normal=np.array(sha(NORMAL)),
        ordinary=np.array([6, 0]),
        audit=flags,
        alarmAudit=audit,
        crossed=np.array(sha(crossed(i))),
        scores=scores,
    )
    model.save(dest, doc)
    with dest.with_suffix(".json").open("x") as f:
        print(json.dumps(timing, indent=2, sort_keys=True, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path)
    parser.add_argument("--panel", type=int, choices=range(4))
    args = parser.parse_args()
    if args.panel is None:
        prepare()
    else:
        assert args.model is not None
        run(args.panel, args.model)

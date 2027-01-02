"""R5237-5244. Cache shifted-duration predictions before target acquisition."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_short_predict as base
import rtm_carry_online_budget_variance_inputs as inputs
import torch

routed, common, dual = base.routed, base.common, base.dual
model, sha, ROOT = base.model, base.sha, inputs.panels.ROOT
NORMAL, NORMAL_LOCK = base.NORMAL, base.NORMAL_LOCK
MODELS, SOURCES = base.MODELS, base.SOURCES
locks, transform, untied = base.locks, base.transform, base.untied
prepare, check_scores = base.prepare, base.check_scores


def crossed(i):
    return ROOT / f"rtm-autoresearch-{5237 + i}-variance-cross.npz"


def output(i):
    return ROOT / f"rtm-autoresearch-{5241 + i}-variance-scores.npz"


@torch.no_grad()
def run(i, checkpoint):
    dest = output(i)
    assert not dest.exists() and not dest.with_suffix(".json").exists()
    assert sha(NORMAL) == NORMAL_LOCK
    with np.load(NORMAL) as f:
        data = dict(f)
    weights = locks()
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
            5237 + i,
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
            int(f["trial"]) == 5237 + i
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
            dual.predict(reader, torch.from_numpy(x), pred, clock)
            scores.append(pred["scores"])
            checks.append(pred["audit"])
            times.append(clock["read"])
            print(i, j, seed, clock["read"]["internal"], flush=True)
    timing["read"] = times
    scores = np.stack(scores).reshape(3, 5, 6, len(features["x"]), 2)
    flags = np.stack(checks)
    check_scores(scores, flags, x, h)
    assert torch.equal(before, reader.base.net.ordinary())
    doc.update(features)
    doc.update(
        input=np.array(source),
        weights=weights,
        independent=untied(x),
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

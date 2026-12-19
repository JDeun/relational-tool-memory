"""R3447–3449. Run the R3372 trust readers without access to fresh outcomes."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_budget_cause_score as cause
import rtm_carry_online_budget_inputs as data
import rtm_carry_online_current_second_prospective as old
import torch

model = old.model
panel = data.panel
fit = cause.fit
METHODS = cause.score.METHODS
SEEDS = cause.study.SEEDS
SCORE = data.PATH.with_name("rtm-autoresearch-3372-cause-score.json")
PATH = data.PATH.with_name("rtm-autoresearch-3449-trust-predictions.npz")
TIMES = PATH.with_suffix(".json")


def weights():
    assert (
        model.sha(SCORE)
        == "f4c9ae0682b3a3fbf6681d6a23cccb8eaaac864cc19582693774e1d43c428e6c"
    )
    prior = json.loads(SCORE.read_text())
    assert tuple(prior["seeds"]) == SEEDS and tuple(prior["methods"]) == METHODS
    paths = [cause.study.output(s) for s in SEEDS]
    for seed, path in zip(SEEDS, paths, strict=True):
        assert model.sha(path) == prior["repeats"][str(seed)]["weights"]
    return paths


def inputs(d, f):
    steps = d["steps"]
    arrival = steps[:, 5] + 2
    next_step = steps[:, 6]
    assert (np.diff(steps, axis=1) > 0).all() and arrival.max() < 64
    one = f["one"]
    two = f["pairs"][:, :, :, 5]
    assert not np.where(np.arange(64) >= arrival[:, None, None], 0, one - two).any()
    e, q0, q1, v = np.moveaxis(f["grid"][..., 5, :], -1, 0)
    np.testing.assert_allclose(v, e * (1 - e) * (q1 - q0) ** 2, atol=1e-14, rtol=0)
    causes = f["rows"][..., 1, 5:]
    np.testing.assert_allclose(
        causes.sum(-1) + f["rows"][..., 0, 6], 1.0, atol=1e-12, rtol=0
    )
    np.testing.assert_array_equal(causes[0], causes[1])
    corrected = (d["flips"] >> 5) & 1
    mean = q0 + e * (q1 - q0)
    expected = (corrected - e) * (q1 - q0)

    def pack(*args):
        return np.stack(np.broadcast_arrays(1.0, *args), -1)

    left = pack(e, q0, q1, *np.moveaxis(causes, -1, 0), (arrival[:, None] - 2) / 63)

    def read_at(clock):
        pos = clock[None, :, None, None]
        p, q = (np.take_along_axis(z, pos, axis=-1)[..., 0] for z in (one, two))
        right = pack(
            corrected, p, q, q - p, expected, (clock >= next_step)[:, None], p - mean
        )
        return np.stack((left, right), -2)

    early = read_at(arrival)
    late = read_at(np.maximum(arrival, next_step))
    use = next_step > arrival
    np.testing.assert_array_equal(early[:, ~use], late[:, ~use])
    assert early.shape == late.shape == (2, 256, 9, 2, 8)
    return early, late, use


def compact(d, f):
    early, late, use = inputs(d, f)
    result = {}
    for stage, x in (("initial", early), ("refresh", late[:, use])):
        unique, idx = np.unique(x.reshape(-1, 16), axis=0, return_inverse=True)
        result[stage + "_unique"] = unique
        result[stage + "_index"] = idx.reshape(x.shape[:-2])
    return result


def rates(d, z):
    use = d["steps"][:, 6] > d["steps"][:, 5] + 2

    def read(stage):
        raw = z[stage + "_scores"]
        return (1 / (1 + 0.25 * np.exp(-2 * raw)))[:, :, z[stage + "_index"]]

    initial = read("initial")
    after = initial.copy()
    after[:, :, :, use] = read("refresh")
    assert initial.shape == after.shape == (5, 6, 2, 256, 9)
    assert (initial[:, 5] == 0.8).all() and (after[:, 5] == 0.8).all()
    return initial, after


@torch.no_grad()
def predict(reader, d):
    old.old.prior.check()
    (w,) = old.old.prior.alarm.weights()
    assert reader.scale[False] == float(w["scale"])
    prompt = torch.from_numpy(d["x"][:, :, :4].reshape(-1, 2, 8))
    weight = torch.from_numpy(w["internal"])
    audit = model.audit(reader, prompt[::576], weight)
    start = perf_counter()
    alarm = torch.cat(
        [
            old.old.prior.alarm.fit.scores(reader, b, "internal", weight)
            for b in prompt.split(256)
        ]
    )
    times = {"alarm": perf_counter() - start}
    doc = old.prepare(d, alarm.reshape(256, 9, 4).numpy(), panel)
    doc["alarmAudit"] = audit
    doc.update(compact(d, doc))
    for stage in ("initial", "refresh"):
        rows = torch.from_numpy(doc[stage + "_unique"].reshape(-1, 2, 8))
        scores = []
        audits = []
        times[stage] = []
        for path in weights():
            with np.load(path) as f:
                saved = {"w_" + k: f["w_" + k] for k in fit.base.FIT}
            timing = {"read": {}}
            fit.base.predict(reader, saved, rows, timing)
            times[stage].append(timing["read"])
            audits.append(saved["audit"])
            scores.append(np.stack([saved[k] for k in METHODS[:6]]))
        doc[stage + "_scores"] = np.stack(scores)
        doc[stage + "_audit"] = np.stack(audits)
    rates(d, doc)
    return doc, times


def run(path):
    assert not PATH.exists() and not TIMES.exists()
    with np.load(data.PATH) as f:
        data.verify(f)
        d = dict(f)
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
    doc, times = predict(reader, d)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    doc.update(
        ordinary=np.array([6, 0]),
        seeds=np.array(SEEDS),
        input=np.array(model.sha(data.PATH)),
        weights=np.array([model.sha(p) for p in weights()]),
    )
    model.save(PATH, doc)
    with TIMES.open("x") as out:
        print(json.dumps(times, indent=2, sort_keys=True, allow_nan=False), file=out)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

"""R3237–3238. Frozen alarm, two delayed replies and pre-target Qwen decisions."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_current_increment_read as old
import rtm_carry_online_current_recall_score as recall
import rtm_carry_online_current_second_bounded as bounded
import rtm_carry_online_current_second_inputs as data
import rtm_carry_online_current_second_rank as rank
import torch

gate = bounded.gate
panel = rank.panel
model = gate.model
PATH = data.PATH.with_name("rtm-autoresearch-3238-second-predictions.npz")
REFERENCE = old.evidence.ref


def first_review(d, alarm):
    stops = old.earlier.schedule(d["x"], alarm)
    first = np.stack([recall.choices(d["grid"], s, {})["updated"] for s in stops])
    h, p = np.indices(first.shape[1:])
    steps = d["steps"]
    due = steps[h, stops] + 2
    assert (due <= steps[:, 5, None]).all()
    one = np.where(
        np.arange(64) >= due[..., None], d["verified"][h, p, first], d["base"]
    )
    return stops, first, one


def prepare(d, alarm, source):
    stops, first, one = first_review(d, alarm)
    batches = []
    with patch.object(REFERENCE, "panel", source):
        for i, (args, slots, bits) in enumerate(REFERENCE.rows()):
            np.testing.assert_array_equal(args[3], d["steps"][i])
            raw = panel.mix.tree.tree(args, slots)
            obs = int(bits @ (1 << np.arange(8))) ^ d["flips"][i]
            receipt = rank.data.receipt(raw, args[3], obs)
            v = panel.row(
                raw,
                d["steps"][i],
                obs,
                d["flips"][i],
                first[:, i],
                d["base"][i],
                one[:, i],
            )
            batches.append((*v, receipt))
            if (i + 1) % 32 == 0:
                print("predictions", i + 1, flush=True)
    g, blind, pairs, errors, rec = zip(*batches, strict=True)
    doc = {
        "grid": np.stack(g, 1),
        "blind": np.stack(blind, 1),
        "pairs": np.stack(pairs, 1),
        "error": np.asarray(errors),
    }
    panel.check(doc, d["steps"], d["flips"], first, one)
    rows = rank.features(d["x"], d["steps"], np.stack(rec), doc["grid"])[..., 5, :, :]
    assert rows.shape == (2, 256, 9, 2, 8) and not rows[..., 1, 1].any()
    np.testing.assert_allclose(
        rows[..., 1, 2], doc["blind"][..., 5, 0], rtol=0, atol=1e-12
    )
    return {
        **doc,
        "rows": rows,
        "first": first,
        "one": one,
        "stop": stops,
        "alarm": alarm,
    }


@torch.no_grad()
def predict(reader, d):
    old.prior.check()
    (w,) = old.prior.alarm.weights()
    assert reader.scale[False] == float(w["scale"])
    prompt = torch.from_numpy(d["x"][:, :, :4].reshape(-1, 2, 8))
    weight = torch.from_numpy(w["internal"])
    audit = model.audit(reader, prompt[::576], weight)
    alarm = torch.cat(
        [
            old.prior.alarm.fit.scores(reader, b, "internal", weight)
            for b in prompt.split(256)
        ]
    )
    doc = prepare(d, alarm.reshape(256, 9, 4).numpy(), data.panel)
    rows = torch.from_numpy(doc["rows"].reshape(-1, 2, 8))
    scores = {}
    times = {"read": {}}
    assert model.sha(gate.fit.PATH) == gate.a.data.SCORES
    with np.load(gate.fit.PATH) as f:
        for k in gate.fit.old.FIT:
            scores["w_" + k] = f["w_" + k]
    gate.fit.old.predict(reader, scores, rows, times)
    raw = {k: scores[k].reshape(2, 256, 9) for k in rank.KINDS}
    grid = doc["grid"][..., 5, :]
    plain = doc["blind"][..., 5, :]
    s = gate.margin(grid[..., 0])
    v = np.stack(
        [
            np.zeros_like(s),
            grid[..., 0],
            grid[..., 3],
            plain[..., 3],
            *(raw[k] for k in gate.trial.pair.KINDS),
            s + 2 * np.tanh(raw["internal"]),
        ]
    )
    assert v.shape == (10, 2, 256, 9) and not raw["relationOff"].any()
    return {
        **doc,
        "scores": v,
        "audit": scores["audit"],
        "alarmAudit": audit,
        "off": raw["relationOff"],
    }


def run(path):
    with np.load(data.PATH) as f:
        data.verify(f)
        d = {k: f[k] for k in f.files}
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    doc = predict(reader, d)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    model.save(
        PATH,
        {
            **doc,
            "input": np.array(model.sha(data.PATH)),
            "weight": np.array(gate.a.data.SCORES),
            "ordinary": np.array([6, 0]),
        },
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]))

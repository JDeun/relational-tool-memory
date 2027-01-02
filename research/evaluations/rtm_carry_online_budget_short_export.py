"""R4525-4526. Export unique, unlabelled R4388 writes and verify Gemma transfer."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_port_score as port
import rtm_carry_online_budget_short_predict as pred
import torch

ROOT = pred.ROOT
INPUT = ROOT / "rtm-autoresearch-4525-short-input.npz"
RESULT = ROOT / "rtm-autoresearch-4526-short-gemma.npz"
MODEL = "gemma-e2b"


def weights():
    a = pred.locks()[0]
    w = []
    for s in pred.dual.train.SEEDS:
        with np.load(pred.MODELS[0].output(s)) as f:
            w.append(f["w_internal"])
    return np.stack(w), a


def load(i):
    with (
        np.load(pred.inputs.path(i)) as a,
        np.load(pred.output(i)) as f,
        np.load(pred.crossed(i)) as c,
    ):
        d, doc = dict(a), dict(f)
        assert str(doc["input"]) == str(c["source"]) == pred.sha(pred.inputs.path(i))
        assert str(doc["crossed"]) == pred.sha(pred.crossed(i))
        assert str(c["predictions"]) == pred.common.previous_hash(doc)
        assert int(c["trial"]) == 4517 + i and float(c["error"]) < 1e-10
        cross = c["cross"]
        ab = cross[0]
    assert pred.sha(pred.NORMAL) == str(doc["normal"]) == pred.NORMAL_LOCK
    pred.inputs.verify(i, d)
    assert doc["ordinary"].tolist() == [6, 0] and doc["alarmAudit"].max() < 1e-8
    stop, first, one = pred.common.old.old.first_review(d, doc["alarm"])
    for key, val in (("stop", stop), ("first", first), ("one", one)):
        np.testing.assert_array_equal(doc[key], val)
    pred.common.factor.panel.check(doc, d["steps"], d["flips"], first, one)
    for key, value in pred.common.compact(d, doc, ab).items():
        np.testing.assert_array_equal(doc[key], value)
    with np.load(pred.NORMAL) as normal, np.load(pred.dual.fit.base.rank.PATH) as rank:
        np.testing.assert_array_equal(doc["weights"], pred.locks())
        x = pred.transform(doc["x"], normal)
        pred.check_scores(doc["scores"], doc["audit"], x, rank["h"] / rank["scale"])
    np.testing.assert_array_equal(doc["independent"], pred.untied(x))
    return d, doc, cross, x


def build():
    table = [load(i)[3] for i in range(4)]
    w, locks = weights()
    all_x = np.concatenate(table)
    unique, ix = np.unique(all_x, axis=0, return_inverse=True)
    index = np.split(ix.ravel(), np.cumsum([len(x) for x in table])[:-1])
    for rows, subset in zip(table, index, strict=True):
        np.testing.assert_array_equal(unique[subset], rows)
    assert 0 < len(unique) <= 4 * 2 * 256 * 9 * 2
    return {"x": unique, "w": w, "weights": locks}, index


def verify(path=RESULT):
    data, idx = build()
    with np.load(INPUT) as f:
        assert set(f.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(f[key], value)
    with (
        patch.dict(port.port.FILES, {MODEL: "4526-short-gemma"}),
        patch.object(port, "INPUT", pred.sha(INPUT)),
    ):
        assert path.name == RESULT.name
        scores, meta = port.read(MODEL, data, path.parent)
    return [scores[:, :, i] for i in idx], meta


def check():
    # Validate the portable reader on old weights, then check current input layout.
    import rtm_carry_online_budget_frozen_export as old

    old.check()
    w, locks = weights()
    assert w.shape == (5, 2, 8, 8) and locks.shape == (5,) and np.isfinite(w).all()
    with np.load(pred.dual.train.PATH) as f:
        rows = f["x"].reshape(-1, 2, 8)
    unique, ix = np.unique(
        np.concatenate([rows, rows[::-1]]), axis=0, return_inverse=True
    )
    np.testing.assert_array_equal(
        unique[ix.ravel()], np.concatenate([rows, rows[::-1]])
    )
    print("checked new weights", len(rows), locks.tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--verify", type=Path)
    args = p.parse_args()
    if args.check:
        check()
    elif args.verify:
        print(verify(args.verify)[1])
    else:
        payload, _ = build()
        pred.model.save(INPUT, payload)
        print("rows", len(payload["x"]))

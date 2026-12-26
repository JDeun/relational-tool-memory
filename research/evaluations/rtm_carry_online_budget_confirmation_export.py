"""R5448-5449. Export unique, unlabelled R4388 writes and verify Gemma transfer."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_centered_port_score as port
import rtm_carry_online_budget_confirmation_predict as pred
import rtm_carry_online_budget_short_export as base
import torch

ROOT = pred.ROOT
INPUT = ROOT / "rtm-autoresearch-5448-confirmation-input.npz"
RESULT = ROOT / "rtm-autoresearch-5449-confirmation-gemma.npz"
MODEL = "gemma-e2b"


weights = base.weights
check = base.check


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
        assert int(c["trial"]) == 5440 + i and float(c["error"]) < 1e-10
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
    with patch.object(base, "load", load):
        return base.build()


def verify(path=RESULT):
    data, idx = build()
    with np.load(INPUT) as f:
        assert set(f.files) == set(data)
        for key, value in data.items():
            np.testing.assert_array_equal(f[key], value)
    with (
        patch.dict(port.port.FILES, {MODEL: "5449-confirmation-gemma"}),
        patch.object(port, "INPUT", pred.sha(INPUT)),
    ):
        assert path.name == RESULT.name
        scores, meta = port.read(MODEL, data, path.parent)
    return [scores[:, :, i] for i in idx], meta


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

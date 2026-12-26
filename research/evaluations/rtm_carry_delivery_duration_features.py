"""R1981. Build fresh prefix inputs and conditional forecasts without querying outcomes."""

import hashlib
import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_duration_panel as panel
import rtm_carry_delivery_fresh as fresh
import rtm_carry_delivery_stopping_data as data
import torch

study = data.study
run = data.run
sha = data.sha
PATH = panel.PATH.with_name("rtm-autoresearch-1981-prefix.npz")


def digest(a):
    return hashlib.sha256(a.astype("<f8", copy=False).tobytes()).hexdigest()


def prepare(lock):
    assert sha(panel.PATH) == lock
    raw = panel.b.fresh.read(panel.PATH)
    assert raw["run"] == 1980
    with patch.object(panel.prior, "fresh", panel.fresh):
        base, values = fresh.build(raw["entries"])
    ref = fresh.review(base, values)
    p, impact = study.conditional(values, base["steps"], base["predictions"][-1])
    parts, decisions = [], []
    forecasts = hashlib.sha256()
    for i, ts in enumerate(base["steps"]):
        x, targets = data.inputs(values, ts, base["offsets"][i], p, impact, ref["x"][i])
        positions = run.indices(ts, base["offsets"][i], 0)[:, ts]
        rank, slot = study.choose(impact[:, positions].transpose(2, 1, 0))
        np.testing.assert_array_equal(slot[4:], targets)
        pred = study.forecast(base, p, i, rank, slot)
        same = study.review.actions(ref, base, i)[0][0]
        np.testing.assert_allclose(pred[7], same, rtol=0, atol=2e-12)
        parts.append(x)
        decisions.append(np.stack([rank, slot]).astype(np.uint8))
        forecasts.update(pred.astype("<f8", copy=False).tobytes())
    # Store the prefix tree instead of duplicating the much larger conditional array.
    return {
        "source": np.array(lock),
        "values": values,
        "steps": base["steps"],
        "original": base["original"],
        "offsets": base["offsets"],
        "slots": base["slots"],
        "x": np.stack(parts),
        "decisions": np.stack(decisions),
        "conditional": np.array(digest(p)),
        "base": np.array(digest(base["predictions"])),
        "forecasts": np.array(forecasts.hexdigest()),
    }


def replay(doc):
    base = {k: doc[k] for k in ("steps", "original", "offsets", "slots")}
    pred = run.integrate(doc["values"], base["steps"], run.priors())
    assert digest(pred) == str(doc["base"])
    base["predictions"] = pred
    p, _ = study.conditional(doc["values"], base["steps"], pred[-1])
    assert digest(p) == str(doc["conditional"])
    return base, p


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare(sys.argv[1])
    replay(doc)
    fresh.save(PATH, doc)
    print(doc["forecasts"], doc["x"].shape)

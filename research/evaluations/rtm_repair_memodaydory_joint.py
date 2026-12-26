"""Pre-outcome capture of historical calibration and eight-read tool decisions."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_jointplan as plan
from rtm_prefix_locks import PINS
from rtm_repair_memodaycopyplan_data import read
from rtm_repair_memodaycopyplan_measure import inputs, policies
from rtm_repair_memodaydory_jointmeasure import measure
from rtm_repair_memodaydory_jointproof import verify
from rtm_repair_memodaydory_sentinel import PAIRED
from rtm_repair_memodaydory_sentinelmeasure import controls
from rtm_repair_memodayscalelog_data import read as history

META = {
    "registration": "537b94823ed29f28562fae855a5487e69dea7be1",
    "sources": [PINS[9329], PINS[9668], PAIRED],
    "readers": ["source", "three", "assume", "learn"],
    "links": list(plan.LINKS),
    "seeds": list(range(976701, 976707)),
    "layout": "History, copy, twin, phase, link, reader, site or probe. Prior flags record any target and any diagnostic error per earlier round. Current reader receives only count, historical directions, fixed order and query responses.",
}


def past(n):
    """Record 8 corrected episodes, sharing draws across the three diagnostics."""
    rng = np.random.default_rng(976704)
    e = rng.choice([1, 12], size=(n, 8))
    other = rng.choice([1, 12], size=(n, 8))
    target = (rng.integers(32, size=(n, 8, 3)) < e[..., None]).any(-1)
    thresholds = np.stack([e, other, 13 - e], axis=1)
    probes = rng.integers(32, size=(n, 1, 8, 3))
    flags = (probes < thresholds[..., None]).any(-1)
    pairs = np.stack((np.broadcast_to(target[:, None], flags.shape), flags), axis=-1)
    return {
        "episodes": pairs,
        "prior": (flags == target[:, None]).sum(-1, dtype=np.int8),
    }


def fresh(folder):
    path = folder / "joint.json"
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(folder)
    table, roots = plan.policy()
    proven = verify(table)
    exact = plan.expected(roots)
    np.testing.assert_array_equal(proven["rootHits"], exact["rootHits"])
    bank = inputs(history(9329)["route"], 976701)
    bank.update(past(512), sentinel=controls(512, 976703))
    targets, belief = policies(read(9668))
    raw = measure(bank, table, targets[1], belief)
    for key in ("pred", "reply", "site", "copy"):
        np.testing.assert_array_equal(raw[key][:, :, :, :2], raw[key][:, :, :, 2:])
    io.save(path, {**META, "exact": exact}, {**bank, **raw, "table": plan.rows(table)})


def load(folder, digest):
    path = folder / "joint.json"
    bank = io.load(path, digest)
    meta = json.loads(path.read_text())
    table, roots = plan.policy()
    if any(meta.get(k) != v for k, v in META.items()) or meta["exact"] != plan.expected(
        roots
    ):
        raise ValueError("Different registration or exact expected rewards")
    np.testing.assert_array_equal(bank["table"], plan.rows(table), strict=True)
    return bank, table


if __name__ == "__main__":
    fresh(Path(sys.argv[1]))

"""WALNUT. Join sealed response traces to event truths only for final grading.

All differences use the alternative minus the primary value-write route v.
Leave-one minima omit a complete event (all three answers) or all events
sharing a calibration block. The calibration cost is never charged twice.
"""

import json
import sys
from fractions import Fraction as F
from pathlib import Path

REFERENCE = "v"
LEVELS = ("1/8", "1/2", "7/8")
SIGNS = "-+"
FIELDS = (
    "n",
    "hit",
    "joint",
    "calls",
    "fixed",
    "lost",
    "joint_fixed",
    "joint_lost",
    "action_diff",
    "answer_diff",
    "first_diff",
)


def validate(row):
    if len(row) != 10 or any(s not in (-1, 1) for s in row):
        raise ValueError("expected a signed R,X,Y,ABC and four possible observations")


def unpack(row, trace):
    if (
        not isinstance(trace, str)
        or len(trace) not in (1, 3, 5)
        or trace[-1] not in "0123"
    ):
        raise ValueError("malformed prediction")
    actions = trace[:-1:2]
    if len(set(actions)) != len(actions):
        raise ValueError("repeated confirmation")
    for port, sign in zip(actions, trace[1:-1:2], strict=True):
        if port not in "0123" or sign != SIGNS[row[6 + int(port)] > 0]:
            raise ValueError("unavailable port or mismatched response")
    index = int(trace[-1])
    x, y = 2 * (index // 2) - 1, 2 * (index % 2) - 1
    truth_x, truth_y = row[1:3]
    correct = (x == truth_x, y == truth_y, x * y == truth_x * truth_y)
    return actions, index, correct


def event(current, baseline):
    act, pred, hits = current
    old_act, old_pred, old_hits = baseline
    joint = all(hits)
    old_joint = all(old_hits)
    fixed = tuple(int(x and not y) for x, y in zip(hits, old_hits, strict=True))
    lost = tuple(int(y and not x) for x, y in zip(hits, old_hits, strict=True))
    return {
        "n": 1,
        "hit": sum(hits),
        "qhit": hits,
        "joint": int(joint),
        "calls": len(act),
        "fixed": sum(fixed),
        "lost": sum(lost),
        "qfixed": fixed,
        "qlost": lost,
        "joint_fixed": int(joint and not old_joint),
        "joint_lost": int(old_joint and not joint),
        "action_diff": int(act != old_act),
        "first_diff": int(act[:1] != old_act[:1]),
        "answer_diff": int(pred != old_pred),
    }


def empty():
    return {
        **dict.fromkeys(FIELDS, 0),
        "qhit": [0] * 3,
        "qfixed": [0] * 3,
        "qlost": [0] * 3,
    }


def add(stats, item):
    for k in FIELDS:
        stats[k] += item[k]
    for k in ("qhit", "qfixed", "qlost"):
        for j, count in enumerate(item[k]):
            stats[k][j] += count


def finalize(s):
    n = s["n"]
    if sum(s["qhit"]) != s["hit"] or s["hit"] != n + 2 * s["joint"]:
        raise ArithmeticError("inconsistent joint and question hits")
    if s["fixed"] - s["lost"] != 2 * (s["joint_fixed"] - s["joint_lost"]):
        raise ArithmeticError("inconsistent repair counts")
    s["net"] = F(64 * s["joint"] - s["calls"], 64 * n) if n else None
    return s


class Score:
    def __init__(self):
        self.total = empty()
        self.by_r = {str(r): empty() for r in (-1, 1)}
        self.events = {}
        self.blocks = {}

    def record(self, block, r, outcome):
        add(self.total, outcome)
        add(self.by_r[str(r)], outcome)
        delta = outcome["joint_fixed"] - outcome["joint_lost"]
        self.events[delta] = self.events.get(delta, 0) + 1
        self.blocks[block] = self.blocks.get(block, 0) + delta

    def finish(self):
        if not self.events or not self.blocks:
            raise ValueError("empty score group")
        diff = self.total["joint_fixed"] - self.total["joint_lost"]
        if diff != sum(self.blocks.values()):
            raise ArithmeticError("event/block discrepancy")
        return {
            **finalize(self.total),
            "by_r": {k: finalize(v) for k, v in self.by_r.items()},
            "blocks": len(self.blocks),
            "loo_event": diff - max(self.events),
            "loo_block": diff - max(self.blocks.values()),
        }


def grade(device, log):
    if device["device"] != log["device"] or device["port"] not in range(4):
        raise ValueError("device or calibration port mismatch")
    groups = {k: {} for k in (*LEVELS, "all")}
    names = None
    for i, (block, trace) in enumerate(
        zip(device["blocks"], log["blocks"], strict=True)
    ):
        q = block["q"]
        if (
            q not in LEVELS
            or len(block["calibration"]) != 15
            or len(block["test"]) != 32
        ):
            raise ValueError("bad trial block")
        for row in block["calibration"]:
            validate(row)
        count = sum(row[6 + device["port"]] > 0 for row in block["calibration"])
        if count != trace["positive"]:
            raise ValueError("wrong calibration count")
        paths = trace["predictions"]
        if names is None:
            names = tuple(sorted(paths))
            if REFERENCE not in names:
                raise ValueError("missing primary policy")
            for group in groups.values():
                group.update({name: Score() for name in names})
        if set(paths) != set(names) or any(len(p) != 32 for p in paths.values()):
            raise ValueError("mismatched policy coverage")
        for j, row in enumerate(block["test"]):
            validate(row)
            results = {k: unpack(row, paths[k][j]) for k in names}
            for k, res in results.items():
                item = event(res, results[REFERENCE])
                groups[q][k].record(i, row[0], item)
                groups["all"][k].record(i, row[0], item)
    if names is None or any(len(groups[q][REFERENCE].blocks) != 32 for q in LEVELS):
        raise ValueError("expected 32 calibration blocks per source mixture")
    conditions = {
        q: {k: s.finish() for k, s in group.items()} for q, group in groups.items()
    }
    return {
        "device": device["device"],
        "seed": device["seed"],
        "port": device["port"],
        "conditions": conditions,
    }


def run(devices, logs):
    if len(devices) != 3 or len({d["seed"] for d in devices}) != 3:
        raise ValueError("expected three distinct trial seeds")
    return [grade(d, p) for d, p in zip(devices, logs, strict=True)]


if __name__ == "__main__":
    args = [json.loads(Path(arg).read_text()) for arg in sys.argv[1:]]
    print(json.dumps(run(*args), sort_keys=True, default=str))

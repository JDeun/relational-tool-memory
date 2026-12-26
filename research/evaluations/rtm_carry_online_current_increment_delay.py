"""R3099–3104. Evaluate deferral until k observations after a verified response."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_timing as timing
import torch

trial, frozen, NAMES = timing.trial, timing.frozen, timing.NAMES
prefix = frozen.prior.prev.score.trial.prefix
RESULT = timing.variance.audit.RESULT.with_name("rtm-autoresearch-3098-timing.json")
POLICIES = tuple(
    f"{group}{k}" for group in ("all", "wrong", "correct") for k in range(1, 4)
)


def load(lock):
    assert trial.seal.sha(RESULT) == lock
    old = json.loads(RESULT.read_text())
    assert trial.seal.sha(timing.variance.audit.RESULT) == old["source"]
    data = json.loads(timing.variance.audit.RESULT.read_text())
    items, key, doc = trial.seal.load()
    assert key == data["seal"]
    labels = []
    for item in items:
        v = item["version"]
        path = trial.seal.target(v)
        assert trial.seal.sha(path) == data["sources"][str(v)]["sha256"]
        labels.append(trial.decode(item, trial.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(a) for a in zip(*labels, strict=True)]
    matched = np.array([e["matched"] for e in items], bool).reshape(256, 1)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256, 1)
    masks = {
        "all": np.ones_like(y, bool),
        "fault": phase == 2,
        "change": phase == 1,
        "matchedReturn": matched & (phase == 3),
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel, y.shape),
    }
    with np.load(frozen.data.PATH) as inputs:
        return old, doc, y, masks, inputs["steps"], inputs["flips"]


def timeline(steps, stop, flips, chosen):
    assert (chosen <= stop).all() and (chosen >= 0).all()
    h = np.arange(len(steps))[:, None]
    t = np.arange(64)
    ready = t >= steps[h, stop, None] + 2
    observed = (steps[:, :, None] == t).any(axis=1)[:, None, :]
    count = (observed & ready).cumsum(axis=-1)
    wrong = ready & (((flips >> chosen) & 1).astype(bool)[..., None])
    return ready, wrong, count


def holds(ready, wrong, count):
    return {
        f"{target}{k}": group & (count < k)
        for target, group in (
            ("all", ready),
            ("wrong", wrong),
            ("correct", ready & ~wrong),
        )
        for k in range(1, 4)
    }


def scores(delta, mask):
    assert mask.any()
    v = np.einsum("mhpt,p->mht", delta, trial.W)
    return dict(zip(NAMES, v[:, mask].mean(axis=1).tolist(), strict=True))


def judge(rows):
    verdict = {}
    for policy in POLICIES:
        result = {}
        for n in NAMES:
            diffs = []
            protections = []
            for tag, table in rows.items():
                if tag.endswith("/all"):
                    diffs.append(table[policy][n] - table["now"][n])
                else:
                    protections.append(table[policy][n])
            assert len(diffs) == 4 and len(protections) == 20
            result[n] = {
                "overallLosses": sum(x < 0 for x in diffs),
                "failures": sum(x < 0 for x in protections),
                "pass": min(diffs) >= 0 and min(protections) >= 0,
            }
        verdict[policy] = result
    return verdict


def report(lock):
    old, doc, y, masks, steps, flips = load(lock)
    rows = {}
    checks = []
    errors = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = dict(zip(trial.NAMES, doc["forecast"][t], strict=True))
        base = p["none"]
        original = np.stack([p[n] for n in NAMES])
        flags = holds(*timeline(steps, doc["stop"][t], flips, doc["choices"][t]))
        assert tuple(flags) == POLICIES
        for label, wait in {"now": np.zeros_like(base, bool), **flags}.items():
            pred = np.where(wait, base, original)
            count, err = prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
            assert count > 0 and err < 1e-10
            checks.append([count, err])
            delta = (base - y[:, None, :]) ** 2 - (pred - y[:, None, :]) ** 2
            for j, env in enumerate(("usual", "shifted")):
                s = slice(j * 128, (j + 1) * 128)
                for phase, mask in masks.items():
                    tag = f"{env}/{schedule}/{phase}"
                    vals = scores(delta[:, s], mask[s])
                    rows.setdefault(tag, {})[label] = vals
                    if label in ("now", "correct1"):
                        field = "total" if label == "now" else "hold"
                        errors.extend(
                            abs(v - old["rows"][tag][n][field]) for n, v in vals.items()
                        )
    assert len(errors) == 240 and max(errors) < 1e-12
    for row in rows.values():
        for k in range(1, 4):
            assert len(set(row[f"all{k}"].values())) == 1
            for n in NAMES:
                err = (
                    row[f"all{k}"][n]
                    + row["now"][n]
                    - row[f"correct{k}"][n]
                    - row[f"wrong{k}"][n]
                )
                assert abs(err) < 1e-12
    return {
        "run": 3104,
        "source": lock,
        "maxError": max(errors),
        "prefix": checks,
        "rows": rows,
        "decision": judge(rows),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))

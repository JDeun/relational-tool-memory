"""R920. Release the first withheld check once a second contradiction arrives."""

import json

import numpy as np
import rtm_cause_hold_score as hold
import torch

prior, b, trial = hold.prior, hold.b, hold.trial


def decisions(step, conflict):
    active = np.zeros((2, 64), bool)
    first = None
    repeated = False
    for i in range(64):
        if conflict[step == i].any():
            if first is None:
                first = i
            else:
                repeated = True
        if first is not None and 0 < i - first <= 4:
            active[:, i] = (True, not repeated)
    return active


def forecast(row, paths, base):
    step = row[:, 0].astype(int)
    conflict = row[:, 1] != row[:, 2]
    mask = decisions(step, conflict)
    for j, i in enumerate(step):
        alt = conflict.copy()
        alt[j:] = ~alt[j:]
        np.testing.assert_array_equal(decisions(step, alt)[:, :i], mask[:, :i])
    pred = np.stack([base, base])
    if conflict.any():
        first = int(conflict.argmax())
        for k, i in zip(*np.nonzero(mask), strict=True):
            pred[k, i] = paths[first][i - step[first]]
    return pred, mask


def read(v, suffix):
    data = b.fresh.read(prior.ROOT / f"rtm-autoresearch-{v}-inputs.json.gz")
    ref = json.loads((prior.ROOT / f"rtm-autoresearch-{v}-{suffix}.json").read_bytes())
    assert trial.digest(data) == ref["inputDigest" if v == 918 else "inputs"]
    return [r for group in data["sets"] for r in group["paths"]]


def report():
    raw, _ = prior.read(913, "914-local")
    full, _ = prior.read(915, "915-reliability")
    single, overlap = read(918, "withdraw"), read(919, "hold")
    prior_hold = np.array([r["conflict"] for r in overlap])[..., 0].reshape(3, 128, 64)
    base = full[..., 0, 1:6:2].sum(-1).reshape(3, 128, 64)
    rows = [
        forecast(*items)
        for items in zip(
            raw.reshape(384, 8, 9), single, base.reshape(384, 64), strict=True
        )
    ]
    result, mask = [
        np.stack(v).transpose(1, 0, 2).reshape(2, 3, 128, 64)
        for v in zip(*rows, strict=True)
    ]
    fixed, released = result
    assert (mask[1] <= mask[0]).all()
    _, _, y, phase, novel, _ = hold.single.replay.checks.geometry.inputs()
    upper = prior.ceiling(base, fixed, y)
    loss = (released - y) ** 2
    gain = (base - y) ** 2 - loss
    assert (upper >= gain - 1e-14).all()
    panels = {}
    for i, k in enumerate(hold.phases.IDS):
        row = hold.summary.compare(gain[i])
        row.update(
            novel=float(gain[i, novel[i]].mean()),
            upper=float(upper[i].mean()),
            vsFixed=float(((fixed[i] - y[i]) ** 2 - loss[i]).mean()),
            vs919=float(((prior_hold[i] - y[i]) ** 2 - loss[i]).mean()),
        )
        row["pass"] = (
            row["pass"]
            and row["gain"] >= 0.0005
            and row["novel"] >= 0
            and min(row["vsFixed"], row["vs919"]) > 0
        )
        panels[k] = row
    fault = float(gain[phase == 2].mean())
    return {
        "run": 920,
        "heldTargets": y.size,
        "newTargets": 0,
        "panels": panels,
        "inspectionFault": fault,
        "fixedRows": int(mask[0].sum()),
        "heldRows": int(mask[1].sum()),
        "releasedEarly": int((mask[0] & ~mask[1]).sum()),
        "closeFirstOnly": any(row["upper"] < 0.0005 for row in panels.values()),
        "pass": fault >= -0.005 and all(row["pass"] for row in panels.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())

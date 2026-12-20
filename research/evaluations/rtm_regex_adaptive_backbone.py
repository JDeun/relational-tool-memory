"""R5803/5805. Same frozen writes with full or damped log-odds corrections."""

import argparse
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_regex_adaptive as task
import rtm_regex_alert_backbone as parent
import torch

read = partial(parent.read_states, encode=task.encode)


def logit(x):
    if not ((x > 0) & (x < 1)).all():
        raise ValueError("Non-interior probability")
    return np.log(x) - np.log1p(-x)


def extend(rows, h, post):
    # The same coefficients and readouts are used for both correction strengths.
    raw = rows["conditional"]
    full = raw[:, :, :7]
    half = parent.net.sigmoid((logit(full) + logit(raw[:, :, 7:8])) / 2)
    old = task.old.prior(h)
    mixed = task.prior(h)
    beliefs = np.stack([old, mixed])
    heads = beliefs[:, :, [0, 2]]
    direct = (heads / (heads + beliefs[:, :, 1:2])).transpose(2, 0, 1)
    unadjusted = np.broadcast_to(direct, (len(full), *direct.shape))
    np.testing.assert_allclose(raw[:, :, 7], unadjusted[:, :, 1], rtol=0, atol=1e-12)
    rows["conditional"] = np.concatenate([half, full, unadjusted], axis=2)
    if not post:
        p = parent.combine(np.moveaxis(rows["conditional"], 1, -1))
        p[:, 14:] = beliefs
        rows["belief"] = p
        rows["actions"] = task.choose(p)
    else:
        # Replay both corrections from restored hidden features with no refit.
        traced = rows["trace"][:, 2]
        center = rows["trainCenter"][:, :, 0, None, :]
        scale = rows["trainScale"][:, :, 0, None, :]
        beta = rows["coef"][:, :, 0]
        delta = beta[:, :, 0, None] + (
            ((traced - center) / scale) * beta[:, :, None, 1:]
        ).sum(-1)
        base = logit(unadjusted[:, :, 1])
        recovered = parent.net.sigmoid(
            base[:, :, None] + delta[:, :, None] * np.array([0.5, 1.0])[:, None]
        )
        expected = rows["conditional"][:, :, [0, 7]]
        np.testing.assert_allclose(recovered, expected, rtol=0, atol=1e-8)
        rows["recovered"] = recovered
    return rows


def run(name, model, data, out, responses=None):
    from rtm_carry_online_budget_confirmation_source_live import Live

    v = task.load(data, task.INPUT)
    if set(v) != {"history", "labels", "test", "novel"}:
        raise ValueError("Unexpected training fields")
    post = responses is not None
    number = 5805 if post else 5803
    dest = out / f"rtm-autoresearch-{number}-regex-adaptive-{name}.json"
    out.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    meta = {
        "run": number,
        "registration": task.REG,
        "source": task.INPUT,
        "name": name,
        "arms": task.ARMS,
        "seeds": task.TRAIN,
        "axes": "conditional=sample,head [error,persistent],arm,history; features=sample,optional post head,training then test row,feature kind,coordinate; belief=sample,arm,history,cause; trace=head,clean/damaged/recovered,history,coordinate; recovered=sample,head,half/full,history",
    }
    reader = Live(name, model, out)
    start = perf_counter()
    if post:
        from rtm_regex_adaptive_reply import LOCK

        evidence = task.load(responses, LOCK)
        meta["replies"] = LOCK
        rows, z = parent.answered(reader, v, evidence["answers"], read=read)
    else:
        rows, z = parent.first(reader, v, read=read)
    rows = extend(rows, v["test"], post)
    if post:
        meta["changed"] = rows["changed"].tolist()
        meta["restored"] = rows["restored"].tolist()
        meta["maxRecoveryError"] = float(
            abs(rows["recovered"] - rows["conditional"][:, :, [0, 7]]).max()
        )
    else:
        meta["counts"] = [
            [np.bincount(a, minlength=3).tolist() for a in group]
            for group in rows["actions"]
        ]
    meta["seconds"] = perf_counter() - start
    meta["audit"] = reader.finish(torch.from_numpy(z))
    if meta["audit"]["hiddenBlockRows"] != 9 * (1 + int(post)) * (task.D + task.N):
        raise ValueError("Unequal block counts")
    task.save(dest, meta, rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("qwen", "gemma"))
    for key in ("model", "data", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--responses", type=Path)
    run(**vars(parser.parse_args()))

"""Keep sign and bit in the conditional origin of verification evidence."""

import json

import rtm_repair_memodaydory_winterbraefinch as prev
import torch
from rtm_repair_memodaydory_cragriverfinch import DEST, project, safe477, step

SEEDS = range(458301001, 458301009)


def flatten481(x):
    return x.transpose(2, 3).flatten(1)


def unfold481(tag, x):
    return tag.reshape(len(x), 2, 2, 10).transpose(2, 3)


def carry_b481(tag, flow, x, last, obs, prep, z, dense):
    old, phase, rates, g = last
    signed = old * unfold481(tag, old)
    if dense:
        staged, quick = step.prev.dense_move472(
            step.uplift(signed, phase)[:, None], rates
        )
        keep = g[:, None, None, None]
        total = keep * project(staged[:, 0]) + (1.0 - keep) * quick[:, 0]
    else:
        _, weights, _, r = prep
        bit = signed + r[:, None, :, None] * (signed.flip(-1) - signed)
        moved = (bit[:, :, :, None, :] * weights[:, None, :, :, None]).flatten(2, 3)
        total = torch.zeros_like(x).index_add(2, DEST.flatten(), moved)
    amount = total * obs / z[:, None, None, None]
    return flatten481(amount / safe477(x))


def path_b481(context, coef, w, role="live", record=False, borrow=None):
    return prev.path481(
        context,
        coef,
        w,
        role,
        record,
        borrow,
        width=40,
        reducer=flatten481,
        carry=carry_b481,
        expand=unfold481,
    )


def fit_b481(batch, coef):
    return prev.fit_a481(batch, coef), *prev.a.train478(
        batch, coef, prev.FITS, path_b481
    )


def research_b481(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a481(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["provenance481"] = pred.pop("switch")
    pred["provenance_check481"] = pred.pop("switch_check")
    return prev.a.experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "detail",
        "b481",
        prev.ROLES,
        path_b481,
    )


def study(seeds):
    return prev.a.run_study475(seeds, research_b481, fit_b481)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

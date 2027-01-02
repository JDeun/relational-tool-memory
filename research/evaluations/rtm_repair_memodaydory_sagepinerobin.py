"""Test local continuity against an inversion of the shared movement rule."""

import json

import rtm_repair_memodaydory_foamcreeklark as root
import rtm_repair_memodaydory_wildecoveauk as prev
import torch
from rtm_repair_memodaydory_foamcreeklark import a, scale479

SEEDS = range(456501001, 456501009)


def opposite480(p, delta, x):
    return root.options480(p, -delta, x)[0], scale479(p, delta)


def neutral480(p, delta, x):
    return scale479(p, torch.zeros_like(p)), scale479(p, delta)


def path_c480(context, coef, w, role="live", record=False, borrow=None):
    build = {"aligned": root.options480, "neutral": neutral480}.get(role, opposite480)
    return root.path480(context, coef, w, role, record, borrow, options=build)


FITS = (*root.FITS, "neutral")
ROLES = (*root.ROLES, "aligned", "neutral")


def fit_c480(batch, coef):
    return prev.fit_b480(batch, coef), *a.train478(batch, coef, FITS, path_c480)


def research_c480(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_b480(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["separate480"] = pred.pop("switch")
    pred["separate_check480"] = pred.pop("switch_check")
    return a.experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "opposed",
        "c480",
        ROLES,
        path_c480,
    )


def study(seeds):
    return a.run_study475(seeds, research_c480, fit_c480)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""Use actual likelihood support for dependence at fixed movement and flip rates."""

import json

import rtm_repair_memodaydory_mossbankavocet as prev
import torch

SEEDS = range(452301001, 452301009)


def difference478(raw, p, r, c, w, signal):
    lo, hi = prev.limits478(p, r)
    h = torch.minimum(lo, hi)

    def mass(d):
        r0, r1 = prev.rates478(p, r, d)
        return (raw * torch.stack((1 - r0, r0, 1 - r1, r1), 2)).sum(2)

    pos, neg = mass(h), mass(-h)
    return w * (pos - neg) / prev.safe477(pos + neg)


def amplify478(mem, p, w):
    s, d, y, m = mem
    f = torch.stack(
        ((32 * s / (d + 0.02)).tanh(), d / (d + 1.0), (32 * y / (m + 0.02)).tanh(), p),
        2,
    )
    f0 = f * f.new_tensor([0.0, 1.0, 0.0, 1.0])
    mat = w[:40].view(4, 10)

    def layer(x):
        return (x @ mat + w[40:50]).tanh()

    return ((layer(f) - layer(f0)) @ w[50:]).tanh()


def fixed478(mem, p, w):
    return (32 * mem[0] / (mem[1] + 0.02)).tanh()


def path_b478(context, coef, w, role="live", record=False, borrow=None):
    policy = {"plain": prev.network478, "fixed": fixed478}.get(role, amplify478)
    evidence = prev.residual478 if role == "scaled" else difference478
    return prev.path478(
        context, coef, w, role, record, borrow, evidence=evidence, policy=policy
    )


FITS = (*prev.FITS, "plain", "scaled")
ROLES = (*prev.ROLES, "plain", "scaled", "fixed")


def fit_b478(batch, coef):
    return prev.fit_a478(batch, coef), *prev.train478(batch, coef, FITS, path_b478)


def research_b478(data, core, public, calls, coef, pred, errors, trained):
    earlier, *params = trained
    info, previous = prev.research_a478(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["coupled478"] = pred.pop("switch")
    pred["coupled_check478"] = pred.pop("switch_check")
    return prev.experiment478(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        params,
        "contrast",
        "b478",
        ROLES,
        path_b478,
    )


def study(seeds):
    return prev.run_study475(seeds, research_b478, fit_b478)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

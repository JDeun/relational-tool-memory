"""Disentangle the verification response and the first conflicting observation."""

import json

import rtm_repair_memodaydory_plumstonecurlew as prev
import torch

SEEDS = range(448301001, 448301009)


def features_b476(onset, z, branches, role):
    v, n, h, d = z.log().unbind(1)
    interaction = v - h - n + d
    if role == "minus":
        interaction = -interaction
    if role == "additive":
        interaction = torch.zeros_like(interaction)
    return torch.stack(
        ((v + h - n - d) / 2, (v + n - h - d) / 2, interaction), 1
    ).tanh()


def independent476(pi):
    v, n, h = pi.unbind(1)
    # Independent binary decisions for retaining each observation.
    weights = torch.stack((v * v, n * v, h * v, n * h), 1)
    return weights / weights.sum(1, keepdim=True)


def fit_b476(batch, coef):
    return prev.fit_a476(batch, coef), *prev.train476(
        batch, coef, features_b476, ("live", "output", "additive"), four=True
    )


def research_b476(data, core, public, calls, coef, pred, errors, trained):
    earlier, *more = trained
    info, previous = prev.research_a476(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["fork476"] = pred.pop("switch")
    pred["fork_check476"] = pred.pop("switch_check")
    fitted = more[0]

    def extra(run, bank, active):
        for name, role in (
            ("minus", "minus"),
            ("additive", "additive"),
            ("learn", "additive"),
        ):
            alt = run(role, fitted["additive" if name == "learn" else "live"])[0]
            pred[name + "_b476"] = alt
            errors.append(prev.close(alt[~active], pred["conditional473"][~active]))
        last = []
        direct = []
        pi = None
        for t, (_, _, _, _, event, _, onset, branches, z, outs) in enumerate(bank[1]):
            current = prev.policy476(
                features_b476(onset, z, branches, "live"), fitted["live"], "live"
            )
            if pi is None:
                pi = torch.full_like(current, 1 / 3)
            hit = (event >= 0) & (t == event + 1)
            pi = torch.where(hit[:, None], current, pi)
            mixed = (independent476(pi)[:, :, None] * outs).sum(1)
            last.append(torch.where(active[:, t, None], outs[:, 3], outs[:, 0]))
            direct.append(torch.where(active[:, t, None], mixed, outs[:, 0]))
        pred["d_b476"] = torch.stack(last, 1)
        pred["four_b476"] = torch.stack(direct, 1)
        assert info["fork_events"] == info["quad_events"]

    return prev.experiment476(
        data,
        public,
        calls,
        coef,
        pred,
        errors,
        info,
        previous,
        more,
        "quad",
        "b476",
        features=features_b476,
        four=True,
        extra=extra,
    )


def study(seeds):
    return prev.run_study475(seeds, research_b476, fit_b476)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

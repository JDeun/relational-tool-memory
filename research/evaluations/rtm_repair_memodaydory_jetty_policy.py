"""JETTY. Select a current clause, then consult a calibrated history before a write.

All role supervision resides in the sealed training file. Each possible action
uses its own hypothetical outcomes, before the device can return a new response.
"""

import numpy as np
import rtm_repair_memodaydory_cove_policy as common
import torch
from rtm_repair_memodaydory_jetty_calls import observations
from rtm_repair_memodaydory_jetty_grade import ARMS, SEEDS
from torch import nn
from torch.nn import functional as F

D = torch.float64
EPS = 1e-12


def fit(history, branches, latent):
    law, noise = common.fit(history, branches, latent)
    votes, _ = common.counts(history)
    split = np.isin(votes[:, 3], [1, 2]).mean()
    old = np.clip((1 - np.sqrt(max(0, 1 - 4 * split / 3))) / 2, 0.01, 0.45)
    flips = np.clip((law[3:] - old) / (1 - 2 * old), 0, 1)
    return np.r_[law, old, flips], noise


def panel(history, law, arm):
    if arm in ("plug", "plugLinear", "oracleNoise"):
        law = np.r_[common.KNOWN, 0.1, [0, 0.25, 0.5, 0.875]]
    means, idx = common.panel(history, law[:7], arm)
    if arm not in ("independent", "majority", "withdrawn"):
        old = law[:7].copy()
        old[3:] = law[7]
        past, _ = common.panel(history, old, arm)
        _, signal = common.counts(history)
        delta = np.repeat(law[8 + signal], 48)
        # A shared regime shift. Each member of a three-report history
        # measures the same past convention, not the current one.
        means[:, 3] = delta + (1 - 2 * delta) * past[:, 3]
    return means, idx


def classifier(width, size):
    return nn.Sequential(
        nn.Linear(width, 32, bias=False), nn.Tanh(), nn.Linear(32, size, bias=False)
    ).double()


def ridge(x, y):
    gram = x @ x.T + 0.1 * torch.eye(len(x), dtype=D)
    return x.T @ torch.linalg.solve(gram, 2 * y - 1)


def scale(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-16)


def train(cache, training, seed):
    torch.manual_seed(int(seed))
    text = torch.from_numpy(cache["text"]).double()
    source = torch.from_numpy(cache["base"]).double()
    reads = {
        k: torch.from_numpy(cache[k]).double() for k in ("soft", "fixed", "folded")
    }
    y = torch.tensor(training["roles"], dtype=D)
    active = torch.tensor(training["active"], dtype=torch.long)
    alias = (y[:, 0] != y[:, 1]).double()
    if (
        text.shape[:3] != (192, 2, 4)
        or source.shape != (192, 64)
        or any(r.shape != (192, 2, 2, 64) for r in reads.values())
        or y.shape != (96, 2)
        or active.shape != (96,)
        or not torch.all((active == 0) | (active == 1))
    ):
        raise ValueError("Malformed training or capture")
    center = text[:96].mean((0, 1))
    x = F.normalize(text - center, dim=-1).flatten(2) / 2
    tr = x[:96]
    n = torch.arange(96)
    width = x.shape[-1]
    choose = classifier(width, 1)
    common.optimize(choose, lambda: F.cross_entropy(choose(tr).squeeze(-1), active))
    selected = tr[n, active]
    needs = classifier(width, 1)
    common.optimize(
        needs, lambda: F.binary_cross_entropy_with_logits(needs(selected)[:, 0], alias)
    )
    basic = classifier(width, 2)
    common.optimize(
        basic, lambda: F.binary_cross_entropy_with_logits(basic(selected), y)
    )
    simple = ridge(selected, y)
    both = ridge(tr.flatten(1) / np.sqrt(2), y)
    heads = {"choose": choose, "needs": needs, "basic": basic}
    # Conditional supervision of both signs uses training clauses only.
    logits = basic(selected).detach()
    reference = source[:96]
    for mode in ("soft", "fixed", "constant", "joint"):
        torch.manual_seed(int(seed) + 11)
        head = classifier(64, 2)
        if mode == "joint":
            u = reference[:, None].expand(-1, 2, -1)
        else:
            v = reads["fixed" if mode == "fixed" else "soft"][n, active]
            if mode == "constant":
                v = v[:, 1:2].expand(-1, 2, -1)
            u = v - reference[:, None]
        z = scale(u)
        common.optimize(
            head,
            lambda h=head, f=z: F.binary_cross_entropy_with_logits(
                logits + h(f).diagonal(dim1=1, dim2=2), y
            ),
        )
        heads[mode] = head
    with torch.no_grad():
        # The held-out reader receives only continuous features, never a
        # template index, a correct role, or a label for the active clause.
        test = x[96:]
        clause = choose(test).squeeze(-1).argmax(1)
        chosen = test[n, clause]
        likely = needs(chosen)[:, 0].sigmoid()
        base = basic(chosen)
        models = {
            "direct": base,
            "linear": 6 * chosen @ simple,
            "full": 6 * test.flatten(1) @ both / np.sqrt(2),
        }
        ref = source[96:]
        for k in (
            "soft",
            "fixed",
            "constant",
            "joint",
            "wrong",
            "reverse",
            "folded",
            "restored",
        ):
            h = heads[k if k in ("fixed", "constant", "joint") else "soft"]
            if k == "joint":
                z = ref[:, None].expand(-1, 2, -1)
            else:
                bank = reads[k if k in ("fixed", "folded") else "soft"][96:]
                v = bank[n, 1 - clause if k == "wrong" else clause]
                if k == "reverse":
                    v = v.flip(1)
                elif k == "constant":
                    v = v[:, 1:2].expand(-1, 2, -1)
                elif k == "restored":
                    v = v.clone()
                z = v - ref[:, None]
            models[k] = base + h(scale(z)).diagonal(dim1=1, dim2=2)
        states = {
            "center": center.numpy(),
            "linear": simple.numpy(),
            "full": both.numpy(),
        }
        for k, h in heads.items():
            states.update(
                {k + "_" + key: v.detach().numpy() for key, v in h.state_dict().items()}
            )
        return (
            {k: v.sigmoid().numpy() for k, v in models.items()},
            clause.numpy(),
            likely.numpy(),
            states,
        )


def route(models, likely, idx, belief, arm):
    sign = (belief > 0.5).astype(int)
    enabled = (likely[idx] >= 0.5) & (np.abs(2 * belief - 1) >= 0.2 - EPS)
    if arm == "always":
        enabled = np.ones_like(enabled)
    if arm in ("direct", "linear", "full", "erased", "withdrawn", "plug", "plugLinear"):
        key = {
            "plugLinear": "linear",
            "plug": "direct",
            "erased": "direct",
            "withdrawn": "direct",
        }.get(arm, arm)
        return models[key][idx], np.zeros_like(enabled)
    key = (
        arm
        if arm
        in ("joint", "fixed", "folded", "constant", "wrong", "reverse", "restored")
        else "soft"
    )
    pair = models["direct"][idx].copy()
    # Only the likely convention uses a corrected read, with a confidence
    # check based on prior evidence. The other hypothesis stays available.
    selected = idx[enabled]
    branch = sign[enabled]
    pair[enabled, branch] = models[key][selected, branch]
    return pair, enabled


def select(history, law, noise, models, likely):
    decisions = {}
    records = {}
    for arm in ARMS:
        m, idx = panel(history, law, arm)
        z = common.NOISE if arm in ("oracleNoise", "plug", "plugLinear") else noise
        pair, enabled = route(models, likely, idx, m[:, 3], arm)
        r, l, u, post, acc, loss = common.action_grid(m, pair, z)
        chosen = common.pick(acc, loss, arm)
        records["chosen_" + arm] = np.column_stack(
            (r, l, u, post[np.arange(len(idx)), chosen])
        )
        records["active_" + arm] = enabled
        decisions[arm] = common.digits(chosen)
    for arm in ("nuisance", "restored"):
        if not np.array_equal(records["chosen_internal"], records["chosen_" + arm]):
            raise ArithmeticError("Broken history replay")
    return decisions, records


def policy(cache, history, branches, training):
    law, noise = fit(history["train"], branches, training["latent"])
    raw = {"law": law, "noise": noise}
    choices = {}
    for seed in SEEDS:
        models, clause, likely, state = train(cache, training, seed)
        choices[seed], records = select(
            history["validation"], law, noise, models, likely
        )
        raw.update({seed + "_param_" + k: v for k, v in state.items()})
        raw.update({seed + "_conditional_" + k: v for k, v in models.items()})
        raw.update({seed + "_" + k: v for k, v in records.items()})
        raw[seed + "_clause"] = clause
        raw[seed + "_likely"] = likely
        print("completed choices", seed, flush=True)
    return raw, choices


def forecast(raw, choices, probes):
    observations(choices, probes)
    predictions = {}
    scores = {}
    for seed in SEEDS:
        answers = predictions[seed] = {}
        for arm in ARMS:
            actions = choices[seed][arm]
            z = np.array([common.response(probes, j, k) for j, k in enumerate(actions)])
            grid = raw[seed + "_chosen_" + arm]
            if grid.shape != (6144, 5):
                raise ValueError("Missing counterfactuals")
            prob = grid[np.arange(len(z)), 3 + z]
            scores[seed + "_score_" + arm] = prob
            answers[arm] = {
                "bits": common.bits(prob),
                "defer": common.digits((prob >= 0.25 - EPS) & (prob <= 0.75 + EPS)),
                "prior": common.bits(grid[:, 2]),
                "role": common.bits(grid[:, 0]),
                "lane": common.bits(grid[:, 1]),
            }
        print("completed forecasts", seed, flush=True)
    return scores, predictions


def summarize(cache, raw, scores, choices, predictions, labels):
    # Only the scoring phase may use current roles or the template key.
    y = common.targets(labels["latent"])
    shared = {
        k: float(cache[k])
        for k in ("maxReadError", "maxStateError", "maxSuppressionChange")
    }
    shared.update({k: bool(cache[k]) for k in ("generalIdentity", "replay")})
    shared["changes"] = {str(k): int(v) for k, v in enumerate(cache["changed"].ravel())}
    shared["tokensPerValidationPanel"] = int(cache["lengths"][96:].sum())
    shared["orientationBySignal"] = {
        str(k): int(np.sign(0.5 - v)) for k, v in enumerate(raw["law"][8:])
    }
    stats = {}
    j = np.arange(96)
    form = j % 6 // 2
    active = (j // 12 % 2) ^ (form % 2)
    n = np.arange(6144)
    idx = n // 768 * 12 + n % 12
    for seed in SEEDS:
        probs = {k: scores[seed + "_score_" + k] for k in ARMS}
        for k, p in probs.items():
            if (
                p.shape != (6144,)
                or not np.isfinite(p).all()
                or p.min() < 0
                or p.max() > 1
                or common.bits(p) != predictions[seed][k]["bits"]
            ):
                raise ValueError("Forecast mismatch")
        selected = raw[seed + "_chosen_internal"]
        written = raw[seed + "_active_internal"]
        direct = raw[seed + "_chosen_direct"]
        neutral = raw[seed + "_conditional_direct"][idx].mean(1)
        clause = raw[seed + "_clause"] == active
        need = (raw[seed + "_likely"] >= 0.5) == (form != 1)
        info = {
            **shared,
            "brier": {k: float(((v - y) ** 2).mean()) for k, v in probs.items()},
            "validClause": {str(k): int(clause[form == k].sum()) for k in range(3)},
            "usesConvention": {str(k): int(need[form == k].sum()) for k in range(3)},
            "writeCount": {
                str(k): int(written[form[idx] == k].sum()) for k in range(3)
            },
            "writtenPrompts": len(np.unique(idx[written])),
            "writtenRoleChanges": int(
                (np.abs(selected[:, 0] - direct[:, 0]) > EPS).sum()
            ),
            "editedRoleChanges": int(
                (
                    np.abs(selected[:, 0] - raw[seed + "_chosen_edited"][:, 0]) > EPS
                ).sum()
            ),
            "maxScoreError": float(np.abs(probs["internal"] - probs["folded"]).max()),
            "maxRoleError": float(
                np.abs(selected[:, 0] - raw[seed + "_chosen_folded"][:, 0]).max()
            ),
            "unchangedBypass": bool(
                np.array_equal(selected[~written], direct[~written])
            ),
            "withdrawnNeutral": bool(
                np.allclose(
                    neutral, raw[seed + "_chosen_withdrawn"][:, 0], rtol=0, atol=EPS
                )
            ),
            "reapplied": bool(np.array_equal(selected, raw[seed + "_chosen_restored"])),
            "unrelatedUnchanged": bool(
                np.array_equal(selected, raw[seed + "_chosen_nuisance"])
            ),
            "wiringStable": bool(
                np.array_equal(
                    selected[:, 0].reshape(128, 2, 24)[:, 0],
                    selected[:, 0].reshape(128, 2, 24)[:, 1],
                )
            ),
            "sameActions": choices[seed]["internal"] == choices[seed]["folded"],
        }
        info["mechanism"] = bool(
            all(
                info[name]
                for name in (
                    "generalIdentity",
                    "replay",
                    "withdrawnNeutral",
                    "unchangedBypass",
                    "reapplied",
                    "unrelatedUnchanged",
                    "wiringStable",
                    "sameActions",
                )
            )
            and all(v > 0 for v in info["changes"].values())
            and info["writtenRoleChanges"] > 0
            and info["maxReadError"] <= 1e-10
            and info["maxStateError"] <= 1e-10
            and info["maxSuppressionChange"] > 1e-10
        )
        stats[seed] = info
    return stats

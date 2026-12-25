"""COVE. Factor beliefs learned from training and conditional semantic readers.

There is no task generator, template ID or validation target in the reader.
Branch predictions below are hypothetical, before any new call is made.
"""

import numpy as np
import torch
from rtm_repair_memodaydory_cove_calls import observations
from rtm_repair_memodaydory_cove_grade import ARMS, SEEDS
from torch import nn
from torch.nn import functional as F

EPS = 1e-12
D = torch.float64
KNOWN = np.array([0.3, 0.3, 0.2, 0.1, 0.3, 0.5, 0.8])
NOISE = np.array([0.2, 0.2, 0.1, 0.1])


def counts(history, complement=False):
    paired = np.array([s[:4] for s in history], dtype=int)
    unrelated = np.array([s[5] for s in history], dtype=int)
    signals = np.array([s[4] for s in history], dtype=int)
    if (
        paired.shape != (128, 4, 3, 2)
        or unrelated.shape != (128, 3)
        or not np.isin(paired, [0, 1]).all()
        or not np.isin(unrelated, [0, 1]).all()
        or not np.isin(signals, range(4)).all()
    ):
        raise ValueError("Malformed histories")
    if complement:
        paired ^= 1
        unrelated ^= 1
    evidence = np.bitwise_xor(paired[..., 0], paired[..., 1]).sum(2)
    return evidence, signals


def fit(history, branches, latent):
    votes, signals = counts(history)
    y = np.array(latent, dtype=int)
    measured = np.array(branches, dtype=int)
    if (
        y.shape != (128, 4)
        or measured.shape != (128, 4, 2)
        or not np.isin(y, [0, 1]).all()
        or not np.isin(measured, [0, 1]).all()
    ):
        raise ValueError("Incorrect training records")
    misses = np.where(y == 1, 3 - votes, votes)
    parts = [*misses[:, :3].T, *(misses[signals == s, 3] for s in range(4))]
    if any(not len(a) for a in parts):
        raise ValueError("A training condition is missing")
    law = np.array([(a.sum() + 1) / (3 * len(a) + 2) for a in parts])
    law[np.abs(law - 0.5) < 0.05 - EPS] = 0.5
    fresh = ((measured[..., 0] ^ measured[..., 1]) != y).sum(0)
    return law, (fresh + 1) / (len(y) + 2)


def panel(history, law, arm):
    # Expand counterfactuals only after estimating the common noise rates.
    votes, signals = counts(history, arm == "nuisance")
    if arm == "shuffle":
        votes[:, 3] = np.roll(votes[:, 3], -16)
    if arm == "edited":
        votes[:, 3] = 3 - votes[:, 3]
    if arm == "restored":
        # Exercise edit, withdrawal and reassembly from the original evidence.
        votes[:, 3] = 3 - votes[:, 3]
        votes[:, 3] = -1
        votes[:, 3] = counts(history)[0][:, 3]
    rates = np.column_stack(
        (np.broadcast_to(law[:3], (len(votes), 3)), law[3 + signals])
    )
    a = (1 - rates) ** votes * rates ** (3 - votes)
    b = rates**votes * (1 - rates) ** (3 - votes)
    m = a / (a + b)
    if arm == "majority":
        m[:, 3] = votes[:, 3] >= 2
    if arm == "withdrawn":
        m[:, 3] = 0.5
    n = 128 * 48
    w, rem = divmod(np.arange(n), 48)
    perm, j = divmod(rem, 12)
    x = m[w].copy()
    x[:, 2:] = np.where(np.column_stack((perm // 2, perm % 2)), 1 - x[:, 2:], x[:, 2:])
    return x, 12 * (w // 16) + j


def action_grid(m, roles, noise):
    # E[Y] and slopes d E[Y]/d p_i. Conditional independence makes the
    # slopes exact for finite one-coordinate posterior changes.
    a, b, w, c = m.T
    r0, r1 = roles.T
    role = (1 - c) * r0 + c * r1
    lane = role * (1 - w) + (1 - role) * w
    prior = (1 - lane) * a + lane * b
    slopes = np.stack(
        (1 - lane, lane, (1 - 2 * role) * (b - a), (r1 - r0) * (1 - 2 * w) * (b - a)), 1
    )
    z = noise + (1 - 2 * noise) * m
    cov = (1 - 2 * noise) * slopes * m * (1 - m)
    mass = np.stack((1 - z, z), 2)
    post = prior[:, None, None] + np.stack((-cov, cov), 2) / mass
    if not np.isfinite(post).all() or post.min() < -EPS or post.max() > 1 + EPS:
        raise ArithmeticError("Invalid forecast")
    post = post.clip(0, 1)
    acc = (np.maximum(post, 1 - post) * mass).sum(2)
    brier = (post * (1 - post) * mass).sum(2)
    acc = np.column_stack((acc, np.maximum(prior, 1 - prior)))
    brier = np.column_stack((brier, prior * (1 - prior)))
    post = np.concatenate((post, np.repeat(prior[:, None, None], 2, axis=2)), 1)
    return role, lane, prior, post, acc, brier


def pick(acc, brier, arm):
    mask = np.ones(5, dtype=bool)
    if arm == "effects":
        mask[2:4] = False
    if arm == "skip":
        mask[:4] = False
    good = mask & (acc >= acc[:, mask].max(1, keepdims=True) - EPS)
    loss = np.where(good, brier, np.inf)
    action = (loss <= loss.min(1, keepdims=True) + EPS).argmax(1)
    return np.where(good[:, 4], 4, action)


def digits(v):
    return "".join(map(str, v.astype(int).tolist()))


def bits(v):
    return digits(v > 0.5 + EPS)


def model(width):
    return nn.Sequential(
        nn.Linear(width, 32, bias=False), nn.Tanh(), nn.Linear(32, 2, bias=False)
    ).double()


def optimize(head, loss):
    opt = torch.optim.AdamW(head.parameters(), lr=0.005, weight_decay=0.01)
    for _ in range(48):
        opt.zero_grad(set_to_none=True)
        loss().backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return head.eval()


def contexts(read, arm):
    zero = read[:, 1]
    if arm == "joint":
        x = zero[:, None].expand(-1, 2, -1)
    else:
        order = {"constant": [2, 2], "reverse": [2, 0]}.get(arm, [0, 2])
        x = read[:, order] - zero[:, None]
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-16)


def project(head, read, arm):
    # The same weight count in each compensator. A condition selects the
    # corresponding output, never the true condition of the current world.
    return head(contexts(read, arm)).diagonal(dim1=1, dim2=2)


def readers(cache, roles, seed):
    torch.manual_seed(int(seed))
    text = torch.from_numpy(cache["text"]).double()
    read = torch.from_numpy(cache["read"]).double()
    fold = torch.from_numpy(cache["folded"]).double()
    y = torch.tensor(roles, dtype=D)
    if (
        y.shape != (96, 2)
        or text.shape[:2] != (192, 4)
        or read.shape != (192, 3, 64)
        or fold.shape != read.shape
    ):
        raise ValueError("Wrong prompt collection")
    center = text[:96].mean(0)
    x = F.normalize(text - center, dim=-1).flatten(1) / 2
    train = x[:96]
    ridge = train.T @ torch.linalg.solve(
        train @ train.T + 0.1 * torch.eye(96, dtype=D), 2 * y - 1
    )
    base = model(x.shape[1])
    optimize(base, lambda: F.binary_cross_entropy_with_logits(base(train), y))
    source = base(train).detach()
    heads = {"direct": base}
    # Paired initial weights on the three 64-input heads.
    for arm in ("internal", "constant", "joint"):
        torch.manual_seed(int(seed) + 30)
        h = model(64)
        optimize(
            h,
            lambda head=h, name=arm: F.binary_cross_entropy_with_logits(
                source + project(head, read[:96], name), y
            ),
        )
        heads[arm] = h
    with torch.no_grad():
        logits = base(x[96:])
        test = read[96:]
        result = {"direct": logits, "linear": 6 * x[96:] @ ridge}
        for arm in ("internal", "constant", "joint"):
            result[arm] = logits + project(heads[arm], test, arm)
        result["reverse"] = logits + project(heads["internal"], test, "reverse")
        result["folded"] = logits + project(heads["internal"], fold[96:], "internal")
        # Reconstitute the signed reads from the original sealed capture.
        result["restored"] = logits + project(
            heads["internal"], test.clone(), "internal"
        )
        raw = {"center": center.numpy(), "ridge": ridge.numpy()}
        for name, head in heads.items():
            raw.update(
                {
                    name + "_" + key: v.detach().numpy()
                    for key, v in head.state_dict().items()
                }
            )
        return {k: v.sigmoid().numpy() for k, v in result.items()}, raw


def select(history, law, noise, models):
    decisions = {}
    records = {}
    for arm in ARMS:
        privileged = arm in ("plug", "plugLinear", "oracleNoise")
        m, idx = panel(history, KNOWN if privileged else law, arm)
        source = {
            "plug": "direct",
            "plugLinear": "linear",
            "erased": "direct",
            "withdrawn": "direct",
        }.get(arm, arm)
        pair = models.get(source, models["internal"])[idx]
        r, l, u, post, acc, loss = action_grid(m, pair, NOISE if privileged else noise)
        chosen = pick(acc, loss, arm)
        # Only hypothetical probabilities for the one selected experiment.
        records[arm] = np.column_stack((r, l, u, post[np.arange(len(idx)), chosen]))
        decisions[arm] = digits(chosen)
    if not all(
        np.array_equal(records["internal"], records[k])
        for k in ("nuisance", "restored")
    ):
        raise ArithmeticError("Non-reversible update")
    return decisions, records


def policy(cache, history, branches, training):
    law, noise = fit(history["train"], branches, training["latent"])
    raw = {"law": law, "noise": noise}
    decisions = {}
    for seed in SEEDS:
        models, state = readers(cache, training["roles"], seed)
        decisions[seed], rec = select(history["validation"], law, noise, models)
        raw.update({seed + "_param_" + k: v for k, v in state.items()})
        raw.update({seed + "_conditional_" + k: v for k, v in models.items()})
        raw.update({seed + "_chosen_" + k: v for k, v in rec.items()})
        print("completed choices", seed, flush=True)
    return raw, decisions


def response(probes, j, k):
    if k == "4":
        return 0
    world, sub = divmod(j, 48)
    w, c = divmod(sub // 12, 2)
    before, after = probes[world][k]
    return before ^ after ^ {"0": 0, "1": 0, "2": w, "3": c}[k]


def forecast(raw, choices, probes):
    observations(choices, probes)
    predictions = {}
    scores = {}
    for seed in SEEDS:
        answers = predictions[seed] = {}
        for arm in ARMS:
            actions = choices[seed][arm]
            z = np.array([response(probes, j, k) for j, k in enumerate(actions)])
            grid = raw[seed + "_chosen_" + arm]
            if grid.shape != (6144, 5):
                raise ValueError("Missing counterfactuals")
            prob = grid[np.arange(len(z)), 3 + z]
            scores[seed + "_score_" + arm] = prob
            answers[arm] = {
                "bits": bits(prob),
                "defer": digits((prob >= 0.25 - EPS) & (prob <= 0.75 + EPS)),
                "prior": bits(grid[:, 2]),
                "role": bits(grid[:, 0]),
                "lane": bits(grid[:, 1]),
            }
        print("completed forecasts", seed, flush=True)
    return scores, predictions


def targets(labels):
    y = np.array(labels, dtype=int)
    if y.shape != (128, 4) or not np.isin(y, [0, 1]).all():
        raise ValueError("Wrong held-out targets")
    i = np.arange(6144)
    w = i // 48
    c = y[w, 3] ^ ((i // 12) % 2)
    role = (i % 2) ^ (c * ((i % 6 // 2) != 1))
    lane = role ^ y[w, 2] ^ ((i // 24) % 2)
    return y[w, lane]


def summarize(cache, raw, scores, choices, predictions, labels):
    # Recompute accuracy-independent state and probability diagnostics on device.
    y = targets(labels)
    shared = {}
    for j, sign in enumerate(("negative", "positive")):
        shared[sign] = {
            k: int(cache[k][j])
            for k in ("qChanges", "kChanges", "stateChanges", "bodyTokens")
        }
    shared["generalIdentity"] = bool(cache["generalIdentity"])
    shared["replay"] = bool(cache["replay"])
    shared["tokensPerValidationPanel"] = int(cache["lengths"][96:].sum())
    shared["maxReadError"] = float(np.abs(cache["read"] - cache["folded"]).max())
    shared["orientationBySignal"] = {
        str(k): int(np.sign(0.5 - x)) for k, x in enumerate(raw["law"][3:])
    }
    stats = {}
    for seed in SEEDS:
        probs = {arm: scores[seed + "_score_" + arm] for arm in ARMS}
        for arm, p in probs.items():
            if (
                p.shape != (6144,)
                or not np.isfinite(p).all()
                or p.min() < 0
                or p.max() > 1
                or bits(p) != predictions[seed][arm]["bits"]
            ):
                raise ValueError("Wrong private probability record")
        read = raw[seed + "_chosen_internal"]

        def difference(arm, ref="internal", seed=seed):
            x = raw[seed + "_chosen_" + arm]
            return np.abs(x - raw[seed + "_chosen_" + ref])

        info = {
            **shared,
            "brier": {k: float(((p - y) ** 2).mean()) for k, p in probs.items()},
            "maxScoreError": float(np.abs(probs["internal"] - probs["folded"]).max()),
            "maxRoleError": float(difference("folded")[:, 0].max()),
            "editedRoleChanges": int((difference("edited")[:, 0] > EPS).sum()),
            "changedVsDirect": int((difference("direct")[:, 0] > EPS).sum()),
            "changedVsConstant": int((difference("constant")[:, 0] > EPS).sum()),
            "withdrawnNeutral": bool(
                np.allclose(
                    raw[seed + "_chosen_withdrawn"][:, 0],
                    raw[seed + "_conditional_direct"]
                    .mean(1)
                    .reshape(8, 1, 12)
                    .repeat(64, axis=1)
                    .reshape(-1),
                    rtol=0,
                    atol=EPS,
                )
            ),
            "unrelatedUnchanged": bool(not np.any(difference("nuisance"))),
            "reapplied": bool(not np.any(difference("restored"))),
            "wiringStable": bool(
                np.array_equal(
                    read[:, 0].reshape(128, 2, 24)[:, 0],
                    read[:, 0].reshape(128, 2, 24)[:, 1],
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
                    "unrelatedUnchanged",
                    "reapplied",
                    "wiringStable",
                    "sameActions",
                )
            )
            and all(
                info[sign][k] > 0
                for sign in ("positive", "negative")
                for k in ("qChanges", "kChanges", "stateChanges")
            )
            and shared["maxReadError"] <= 1e-8
            and info["maxScoreError"] <= 1e-8
        )
        stats[seed] = info
    return stats

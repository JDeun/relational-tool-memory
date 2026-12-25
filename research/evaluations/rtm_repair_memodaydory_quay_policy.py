"""QUAY. Separate calibration, learned attention writes and frozen policies."""

import hashlib
from itertools import product

import numpy as np
import rtm_repair_memodaydory_ferry_policy as old
import rtm_repair_memodaydory_quay_native as native
import torch
from rtm_repair_memodaydory_quay_grade import ARMS, CHOICE_ARMS, SEEDS
from torch import nn
from torch.nn import functional as F

D = torch.float64


def votes(row):
    pairs = row["links"]
    if len(pairs) != 3 or any(
        len(pair) != 2 or not set(pair) <= {0, 1} for pair in pairs
    ):
        raise ValueError("Expected three noisy bindings")
    return sum(r ^ k for r, k in pairs)


def fit_law(rows, probes, train):
    law, noise = old.fit_law(rows, probes, train)
    num = [1, 1]
    den = [2, 2]
    for row, t in zip(rows, train, strict=True):
        u = votes(row)
        j = int(u in (0, 3))
        num[j] += int((u >= 2) == t["orientation"])
        den[j] += 1
    split, all_three = [a / b for a, b in zip(num, den, strict=True)]
    theta = torch.tensor([1 - all_three, 1 - split, split, all_three], dtype=D)
    return law, noise, theta


def setup(rows, law, *, train):
    m = []
    anchor = []
    link = []
    prior = []
    index = []
    for j, row in enumerate(rows):
        if len(row["requests"]) != 6 or row["anchor"][:2] != [99, 0]:
            raise ValueError("Invalid ledger")
        count = votes(row)
        for flip, nuisance in product(range(2), range(1 if train else 2)):
            prob = law[old.counts(row, nuisance)].tolist()
            for prompt in range(14):
                m.append(prob)
                anchor.append(row["anchor"][2])
                link.append(3 - count if flip else count)
                prior.append((sum(row["requests"]) + 1) / 8)
                index.append(j // 16 * 14 + prompt)
    return {
        "m": torch.tensor(m, dtype=D),
        "anchor": torch.tensor(anchor, dtype=torch.bool),
        "votes": torch.tensor(link),
        "prior": torch.tensor(prior, dtype=D),
        "index": torch.tensor(index),
    }


def categories(n):
    if n % 14:
        raise ValueError("Expected complete bilingual panels")
    return torch.tensor([0, 1, 0, 1, 0, 1, 2]).repeat_interleave(2).repeat(n // 14)


def rows(n):
    return torch.arange(n).repeat_interleave(4)


def signal(theta, n):
    s = 1 - 2 * theta.repeat(n)
    return torch.stack((s, s.abs()), 1)


def decode(logits, prior, theta):
    p = old.roles(logits.softmax(-1), prior)
    return theta * (1 - p) + (1 - theta) * p


def joint_features(cache, theta):
    i = rows(len(cache["text"]))
    return torch.cat((cache["base"][i], signal(theta, len(cache["text"]))), 1)


def head(width):
    return nn.Sequential(
        nn.Linear(width, 32, bias=False), nn.Tanh(), nn.Linear(32, 3, bias=False)
    )


class Route(nn.Module):
    def __init__(self, width, late):
        super().__init__()
        self.write = nn.Linear(2, 4, bias=False)
        self.head = head(width)
        self.late = late

    def offsets(self, a, theta):
        return 8 * a["scale"] * self.write(signal(theta, len(a["text"]))).tanh()

    def change(self, delta):
        return self.head(
            delta * torch.rsqrt(delta.square().mean(-1, keepdim=True) + 1e-10)
        )

    def forward(self, a, theta):
        i = rows(len(a["text"]))
        ctx = native.compressed(a, i, self.offsets(a, theta), self.late)[0]
        return self.change(ctx - a["base"][i])


def train(cache, table, theta, seed):
    torch.manual_seed(seed)
    center = cache["text"].mean(0)
    x = old.features(cache["text"], center)
    labels = categories(len(x))
    reader = nn.Linear(x.shape[1], 3)
    old.optimize(reader, lambda: F.cross_entropy(reader(x), labels))
    print("completed fit", seed, "reader", flush=True)
    base = reader(x).detach()
    gram = x @ x.T + 0.1 * torch.eye(len(x), dtype=D)
    ridge = x.T @ torch.linalg.solve(gram, F.one_hot(labels, 3).double())
    idx = table["index"]
    gather = 4 * idx + table["votes"]
    joint = joint_features(cache, theta)
    models = {"reader": reader}
    for name in ("internal", "late", "joint"):
        model = (
            head(joint.shape[1])
            if name == "joint"
            else Route(cache["base"].shape[-1], name == "late")
        )

        def loss(model=model, kind=name):
            adjustment = model(joint) if kind == "joint" else model(cache, theta)
            return F.cross_entropy(base[idx] + adjustment[gather], labels[idx])

        models[name] = old.optimize(model, loss)
        print("completed fit", seed, name, flush=True)
    return models, center, ridge


def digest(xs):
    h = hashlib.sha256()
    for x in xs:
        h.update(x.detach().contiguous().numpy().tobytes())
    return np.frombuffer(h.digest(), dtype=np.uint8).copy()


@torch.no_grad()
def render(cache, model, theta, kind):
    n = len(cache["text"])
    clear = kind in ("withdrawn", "erased")
    i = torch.arange(n) if clear else rows(n)
    offset = torch.zeros((n, 4), dtype=D) if clear else model.offsets(cache, theta)
    if kind == "reverse":
        offset = -offset
    summaries = []
    details = []
    changes = []
    att = []
    digests = []
    baseline = []
    for ix, dv in zip(i.split(8), offset.split(8), strict=True):
        ctx, ch, w, x, y = native.explicit(cache, ix, dv, model.late)
        summaries.append(ctx)
        details.append(ch)
        att.append(w)
        digests.append(digest((x, y, ch, w, ctx)))
        if clear:
            baseline.append(digest((cache["x"][ix], cache["y"][ix])))
            if not np.array_equal(baseline[-1], digest((x, y))):
                raise ArithmeticError("Withdrawal failed to restore residuals")
        delta = ch - cache["channels"][ix]
        q, k, _ = delta.chunk(3, -1)
        mask = native.body(cache["pos"][ix], ch.shape[1])
        # Ignore floating noise from differing batch layouts when counting tokens.
        changes.append(
            torch.stack(
                [
                    (q.abs().amax(-1) > 1e-10).logical_and(mask).sum(1),
                    (k.abs().amax(-1) > 1e-10).logical_and(mask).sum(1),
                    mask.sum(1),
                    (w - cache["att"][ix]).abs().sum(1),
                ],
                1,
            )
        )
    ctx = torch.cat(summaries)
    ch = torch.cat(details)
    w = torch.cat(att)
    diff = ctx - cache["base"][i]
    raw = {
        "hash": np.stack(digests),
        "context": ctx.numpy(),
        "change": torch.cat(changes).numpy(),
        "shift": offset.numpy(),
        "channels": ch.numpy(),
        "attention": w.numpy(),
    }
    if clear:
        if float(diff.abs().max()) > 1e-8:
            raise ArithmeticError("No-write features changed")
        return torch.zeros((n * 4, 3), dtype=D), raw
    return model.change(diff), raw


@torch.no_grad()
def choose(cache, table, theta, noise, models, center, ridge):
    x = old.features(cache["text"], center)
    index = table["index"]
    logit = models["reader"](x)
    linear = 6 * x @ ridge
    prior = table["prior"]
    record = table["votes"].clone()
    early = models["internal"]
    ix = rows(len(x))
    z = theta[record]
    raw = {"base": logit.numpy(), "linear": linear.numpy()}
    mixes = {}
    actions = {}
    # Memorize four possible observed vote counts. Never key by a target.
    for arm in CHOICE_ARMS:
        if arm == "edited":
            record = 3 - record
        if arm == "withdrawn":
            record = None
        if arm == "restored":
            if record is not None:
                raise ValueError("Expected prior withdrawal")
            record = table["votes"].clone()
        if arm in ("internal", "late", "reverse", "erased", "withdrawn", "restored"):
            correction, trace = render(cache, models.get(arm, early), theta, arm)
            raw.update({arm + "_" + key: v for key, v in trace.items()})
            if arm == "internal":
                initial = correction
        elif arm == "folded":
            ctx, ch, w = native.compressed(
                cache, ix, early.offsets(cache, theta), False
            )
            raw.update(
                {
                    "folded_context": ctx.numpy(),
                    "folded_channels": ch.numpy(),
                    "folded_attention": w.numpy(),
                }
            )
            correction = early.change(ctx - cache["base"][ix])
        elif arm == "joint":
            correction = models["joint"](joint_features(cache, theta))
        else:
            correction = initial
        if arm in ("erased", "uniform", "withdrawn"):
            p = torch.full_like(prior, 0.5)
        elif arm == "fixed":
            p = mixes["internal"]
        elif arm == "upper":
            # This semantic oracle knows prompt class only. No test labels.
            role = categories(len(x))[index]
            r = torch.where(role == 2, prior, role.double())
            p = z * (1 - r) + (1 - z) * r
        elif arm in ("direct", "linear"):
            p = decode((linear if arm == "linear" else logit)[index], prior, z)
        else:
            use_prior = torch.full_like(prior, 0.5) if arm == "noPrior" else prior
            use_theta = (record >= 2).double() if arm == "certain" else theta[record]
            # 'certain' changes only the posterior interpretation, holding
            # the observed evidence and the internal shift fixed.
            pred = logit[index] + correction[4 * index + record]
            p = decode(pred, use_prior, use_theta)
            raw["role_" + arm] = pred.numpy()
        if not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ArithmeticError("Invalid location probability")
        mixes[arm] = p
        check = old.choose_lane(p, table["m"], noise)
        if arm == "fixed":
            check.zero_()
        actions[arm] = old.digits(check)
        raw["mix_" + arm] = p.numpy()
    return actions, raw


def forecast(table, noise, mixes, choices, lookup):
    m, anchor = table["m"], table["anchor"]
    scores = {}
    for arm in CHOICE_ARMS:
        p = torch.from_numpy(mixes["mix_" + arm])
        k = old.choose_lane(p, m, noise)
        if arm == "fixed":
            k.zero_()
        if choices[arm] != old.digits(k):
            raise ValueError("Wrong confirmation")
        z = torch.tensor(
            [
                old.effect(lookup(i // 56, str(j)), 10 + j)
                for i, j in enumerate(k.tolist())
            ],
            dtype=torch.bool,
        )
        scores[arm] = old.posterior(p, m, anchor, k, z, noise)
        if arm == "internal":
            before = (1 - p) * m[:, 0] + p * m[:, 1]
            scores["before"] = torch.where(anchor, 1 - before, before)
            upper = torch.from_numpy(mixes["mix_upper"])
            scores["upperAtInternal"] = old.posterior(upper, m, anchor, k, z, noise)
    return {k: old.decision(v) for k, v in scores.items()}, {
        k: v.numpy() for k, v in scores.items()
    }


def summarize(private, policy, rows, targets, choices, predictions):
    table = setup(rows, torch.from_numpy(policy["law"]), train=False)
    idx = table["index"].numpy()
    cats = categories(112).numpy()[idx]
    bank = idx * 4 + table["votes"].numpy()
    labels = []
    lanes = []
    for t in targets:
        for flip, _, j, _lang in product(range(2), range(2), range(7), range(2)):
            actual = (t["ambiguous"] if j == 6 else j % 2) ^ t["orientation"] ^ flip
            labels.append(t["outcomes"][actual])
            lanes.append(actual)
    y = np.array(labels)
    summary = {}
    for seed in SEEDS:
        q = {k: private[seed + "_" + k] for k in ARMS}
        if {k: old.decision(v) for k, v in q.items()} != predictions[seed]:
            raise ValueError("Incompatible decisions")

        def field(k, prefix=seed + "_"):
            return policy[prefix + k]

        def same(a, b, field=field, q=q, actions=choices[seed]):
            return (
                field("mix_" + a).tobytes() == field("mix_" + b).tobytes()
                and q[a].tobytes() == q[b].tobytes()
                and actions[a] == actions[b]
            )

        data = {
            "brier": {k: float(np.mean((v - y) ** 2)) for k, v in q.items()},
            "restored": same("internal", "restored")
            and all(
                np.array_equal(field("internal_" + k), field("restored_" + k))
                for k in ("hash", "shift", "context", "channels", "attention", "change")
            ),
            "withdrawn": same("withdrawn", "uniform")
            and same("erased", "uniform")
            and np.array_equal(field("withdrawn_hash"), field("erased_hash")),
            "generalIdentity": bool(policy["generalIdentity"].all()),
            "tokensPerPanel": int(policy["lengths"][112:].sum()) * 64,
            "maxFoldScoreError": float(np.max(np.abs(q["internal"] - q["folded"]))),
            "maxFoldLaneError": float(
                np.max(np.abs(field("mix_internal") - field("mix_folded")))
            ),
            "editedRoleChanges": int(
                np.sum(np.any(field("role_internal") != field("role_edited"), axis=1))
            ),
            "editedContextChanges": int(
                np.sum(
                    np.any(
                        field("internal_context")[bank]
                        != field("internal_context")[
                            idx * 4 + 3 - table["votes"].numpy()
                        ],
                        axis=1,
                    )
                )
            ),
        }
        for k in ("context", "channels", "attention"):
            data["maxFold" + k.title() + "Error"] = float(
                np.max(np.abs(field("internal_" + k) - field("folded_" + k)))
            )
        data["foldExact"] = all(
            v <= 1e-8 for k, v in data.items() if k.startswith("maxFold")
        )
        for arm in CHOICE_ARMS:
            data[arm + "LaneBrier"] = float(np.mean((field("mix_" + arm) - lanes) ** 2))
        for arm in (
            "direct",
            "linear",
            "internal",
            "late",
            "joint",
            "reverse",
            "edited",
        ):
            logit = (
                field("role_" + arm)
                if arm not in ("direct", "linear")
                else field("base" if arm == "direct" else arm)[idx]
            )
            data[arm + "RoleCorrect"] = int(np.sum(np.argmax(logit, axis=1) == cats))
        for arm in ("internal", "late", "reverse"):
            qn, kn, total, dist = field(arm + "_change")[bank].T
            data.update(
                {
                    arm + "QueryTokens": int(qn.sum()),
                    arm + "KeyTokens": int(kn.sum()),
                    arm + "BodyTokens": int(total.sum()),
                    arm + "L1Attention": float(dist.mean()),
                    arm + "ManyTokens": int(np.sum((qn > 1) & (kn > 1))),
                    arm + "AttentionChanges": int(np.sum(dist > 1e-10)),
                }
            )
        summary[seed] = data
    return summary

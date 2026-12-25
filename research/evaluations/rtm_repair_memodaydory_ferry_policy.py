"""FERRY. Keep language, the observed role binding and effect calibration distinct."""

import hashlib

import numpy as np
import rtm_repair_memodaydory_ferry_native as native
import torch
from rtm_repair_memodaydory_ferry_grade import ARMS, CHOICE_ARMS, SEEDS
from torch import nn
from torch.nn import functional as F

D = torch.float64


def effect(pair, u, flip=0):
    if len(pair) != 2 or any(
        row[:2] != [u, j] or len(row) != 3 or row[2] not in (0, 1)
        for j, row in enumerate(pair)
    ):
        raise ValueError("Invalid setting pair")
    return (pair[0][2] ^ flip) ^ (pair[1][2] ^ flip)


def counts(row, flip=0):
    if len(row["old"]) != 2 or any(len(archive) != 5 for archive in row["old"]):
        raise ValueError("Expected two five-pair histories")
    return [
        sum(effect(pair, 5 * k + j, flip) for j, pair in enumerate(lane))
        for k, lane in enumerate(row["old"])
    ]


def fit_law(rows, branches, targets):
    num = torch.ones(6, dtype=D)
    den = num * 2
    errors = 1
    for row, calls, y in zip(rows, branches, targets, strict=True):
        for k, c in enumerate(counts(row)):
            actual = y["outcomes"][k] ^ row["anchor"][2]
            num[c] += actual
            den[c] += 1
            errors += int(actual != effect(calls[k], 10 + k))
    return num / den, errors / (2 + 2 * len(rows))


def setup(rows, law, *, train):
    nuisance = [0] if train else [0, 1]
    m, anchor, bindings, request, index = [], [], [], [], []
    for j, row in enumerate(rows):
        if len(row["requests"]) != 6 or row["anchor"][:2] != [99, 0]:
            raise ValueError("Invalid row")
        for rev in range(2):
            for change in nuisance:
                prior = law[counts(row, change)].tolist()
                for prompt in range(6):
                    m.append(prior)
                    anchor.append(row["anchor"][2])
                    r, k = row["binding"]
                    bindings.append([r, k ^ rev])
                    request.append((1 + sum(row["requests"])) / 8)
                    index.append(6 * (j // 16) + prompt)
    return {
        "m": torch.tensor(m, dtype=D),
        "anchor": torch.tensor(anchor, dtype=torch.bool),
        "binding": torch.tensor(bindings),
        "prior": torch.tensor(request, dtype=D),
        "index": torch.tensor(index),
    }


def direction(entries):
    return (1 - 2 * (entries[:, 0] ^ entries[:, 1])).double()


def labels(rows, targets, *, train):
    lanes = []
    truth = []
    for row, t in zip(rows, targets, strict=True):
        r, k = row["binding"]
        for rev in range(2):
            for _ in range(1 if train else 2):
                for role in (0, 1, t["ambiguous"]):
                    lane = role ^ r ^ k ^ rev
                    truth.extend([t["outcomes"][lane]] * 2)
                    lanes.extend([lane] * 2)
    return torch.tensor(lanes, dtype=D), torch.tensor(truth, dtype=D)


def digits(bits):
    return "".join(map(str, bits.long().tolist()))


def choose_lane(p, m, noise):
    w = torch.stack((1 - p, p), -1)
    z = noise + (1 - 2 * noise) * m
    gain = (w * (1 - 2 * noise) * m * (1 - m)).square() / (z * (1 - z))
    return (gain[:, 1] - gain[:, 0] > 1e-14).long()


def decision(q):
    q = torch.as_tensor(q, dtype=D)
    if not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("Bad probability")
    rounded = (4 * q).round() / 4
    q = torch.where((q - rounded).abs() < 1e-14, rounded, q)
    return {"bits": digits(q > 0.5), "defer": digits((q >= 0.25) & (q <= 0.75))}


def features(t, center):
    return F.normalize(t.double() - center, dim=-1).flatten(1) / 2


def roles(p, prior):
    return p[:, 1] + p[:, 2] * prior


def locate(role, sign):
    return torch.where(sign > 0, role, 1 - role)


def concat(p, prior, sign, m):
    return torch.cat((p, prior[:, None], sign[:, None], m), 1)


class Writer(nn.Module):
    """No combined slot probability enters the writer, or bypasses the head."""

    def __init__(self, cache, kind):
        super().__init__()
        self.kind = kind
        self.register_buffer(
            "ks", cache["k"][:, 2].square().mean().sqrt().clamp_min(1e-8)
        )
        self.register_buffer(
            "vs", cache["v"][:, 2].square().mean().sqrt().clamp_min(1e-8)
        )
        self.dk = nn.Linear(1, cache["k"].shape[-1], bias=False)
        self.dg = nn.Linear(1, 1, bias=False)
        self.dv = nn.Linear(2, cache["v"].shape[-1], bias=False)
        self.hidden = nn.Linear(cache["v"].shape[-1], 32)
        self.output = nn.Linear(32, 1, bias=False)

    def offsets(self, role, sign, reverse=False):
        confidence = (2 * role - 1)[:, None]
        factor = -1 if reverse else 1
        keys = 0 if self.kind == "value" else factor
        k = keys * self.ks * self.dk(confidence).tanh()
        g = keys * 0.5 * self.dg(confidence).flatten().tanh()
        v = (
            factor
            * self.vs
            * self.dv(torch.cat([confidence, sign[:, None]], -1)).tanh()
        )
        return k, v, g

    def read(self, delta):
        x = delta * torch.rsqrt(delta.square().mean(1, keepdim=True) + 1e-20)
        y = self.hidden(x).tanh() - self.hidden(torch.zeros_like(x)).tanh()
        return self.output(y).flatten().sigmoid()

    def forward(self, cache, index, role, sign):
        near, far = native.forward(cache, index, *self.offsets(role, sign))
        return self.read(near if self.kind == "immediate" else far)


def optimize(model, objective):
    model.double()
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    for _ in range(48):
        opt.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    return model.eval()


def train(cache, table, lanes, seed):
    torch.manual_seed(seed)
    center = cache["text"].double().mean(0)
    x = features(cache["text"], center)
    # Three class labels supplied only in the training split.
    classes = torch.arange(3).repeat_interleave(2).repeat(len(x) // 6)
    reader = nn.Linear(x.shape[1], 3)
    optimize(reader, lambda: F.cross_entropy(reader(x), classes))
    print("completed fit", seed, "role", flush=True)
    gram = x @ x.T + 0.1 * torch.eye(len(x), dtype=D)
    ridge = x.T @ torch.linalg.solve(gram, F.one_hot(classes, 3).double())
    index = table["index"]
    p = reader(x).detach().softmax(-1)[index]
    sign = direction(table["binding"])
    role = roles(p, table["prior"])
    models = {"reader": reader}
    for kind in ("internal", "immediate", "value"):
        model = Writer(cache, kind)

        def loss(model=model):
            return F.binary_cross_entropy(model(cache, index, role, sign), lanes)

        models[kind] = optimize(model, loss)
        print("completed fit", seed, kind, flush=True)
    joined = concat(p, table["prior"], sign, table["m"])
    joint = nn.Sequential(nn.Linear(joined.shape[1], 32), nn.Tanh(), nn.Linear(32, 1))
    optimize(
        joint,
        lambda: F.binary_cross_entropy_with_logits(joint(joined).flatten(), lanes),
    )
    models["joint"] = joint
    print("completed fit", seed, "joint", flush=True)
    return models, center, ridge


def digest(t):
    return np.frombuffer(
        hashlib.sha256(t.contiguous().numpy().tobytes()).digest(), dtype=np.uint8
    ).copy()


@torch.no_grad()
def explicit(model, cache, index, role, sign, arm):
    chunks = []
    audit = []
    for i, r, s in zip(index.split(128), role.split(128), sign.split(128), strict=True):
        shift = model.offsets(r, s, reverse=arm == "reverse")
        if arm == "withdrawn":
            shift = tuple(torch.zeros_like(x) for x in shift)
        near, far, state, end, base, plain = native.forward(
            cache, i, *shift, folded=False, reset=arm == "reset", trace=True
        )
        chunks.append((near, far))
        audit.append(
            (
                digest(state),
                digest(end),
                int((state != base).flatten(1).any(1).sum()),
                int((end != plain).flatten(1).any(1).sum()),
                float((state - base).abs().mean()),
                float((end - plain).abs().mean()),
            )
        )
    near, far = (torch.cat(c) for c in zip(*chunks, strict=True))
    h1, h2, n1, n2, l1, l2 = zip(*audit, strict=True)
    data = {
        "stopHash": np.stack(h1),
        "endHash": np.stack(h2),
        "stopChange": np.array(n1),
        "endChange": np.array(n2),
        "stopL1": np.array(l1),
        "endL1": np.array(l2),
        "near": near.numpy(),
        "far": far.numpy(),
    }
    return model.read(near if model.kind == "immediate" else far), data


@torch.no_grad()
def choose(cache, table, noise, models, center, ridge):
    x = features(cache["text"], center)
    index = table["index"]
    text = models["reader"](x).softmax(-1)
    linear = (6 * x @ ridge).softmax(-1)
    probs = text[index]
    prior = table["prior"]
    role = roles(probs, prior)
    record = table["binding"].clone()
    sign = direction(record)
    internal = models["internal"]
    raw = {"text": text.numpy(), "linearText": linear.numpy(), "role": role.numpy()}
    mixes = {}
    actions = {}
    for arm in CHOICE_ARMS:
        if arm == "direct":
            p = locate(role, sign)
        elif arm == "linear":
            p = locate(roles(linear[index], prior), sign)
        elif arm == "joint":
            p = (
                models["joint"](concat(probs, prior, sign, table["m"]))
                .flatten()
                .sigmoid()
            )
        elif arm == "uniform":
            p = torch.full_like(prior, 0.5)
        elif arm == "fixed":
            p = mixes["internal"]
        elif arm == "upper":
            known = torch.arange(3).repeat_interleave(2).repeat(len(x) // 6)[index]
            p = locate(torch.where(known == 2, prior, known.double()), sign)
        elif arm == "folded":
            small = {k: v for k, v in cache.items() if k not in native.REFERENCE}
            _, far = native.forward(small, index, *internal.offsets(role, sign))
            p = internal.read(far)
            raw["folded_far"] = far.numpy()
        else:
            model = models.get(arm, internal)
            use_role = role
            use_sign = sign
            if arm == "noPrior":
                use_role = roles(probs, torch.full_like(prior, 0.5))
            if arm == "edited":
                record[:, 1] ^= 1
                use_sign = direction(record)
            if arm == "withdrawn":
                record = None
                use_sign = torch.zeros_like(sign)
            if arm == "restored":
                if record is not None:
                    raise ValueError("Withdrawal missing")
                record = table["binding"].clone()
                use_sign = direction(record)
            p, detail = explicit(model, cache, index, use_role, use_sign, arm)
            raw.update({arm + "_" + key: val for key, val in detail.items()})
        if not torch.isfinite(p).all():
            raise ValueError("Bad lane probability")
        mixes[arm] = p
        k = choose_lane(p, table["m"], noise)
        if arm == "fixed":
            k.zero_()
        actions[arm] = digits(k)
        raw["mix_" + arm] = p.numpy()
    return actions, raw


def posterior(p, m, anchor, k, z, noise):
    updated = m.clone()
    idx = torch.arange(len(p))
    s = m[idx, k]
    lr = torch.where(z, torch.full_like(s, 1 - noise), torch.full_like(s, noise))
    updated[idx, k] = s * lr / (s * lr + (1 - s) * (1 - lr))
    prob = (1 - p) * updated[:, 0] + p * updated[:, 1]
    return torch.where(anchor, 1 - prob, prob)


def forecast(table, noise, mixes, choices, lookup):
    m, anchor = table["m"], table["anchor"]
    scores = {}
    for arm in CHOICE_ARMS:
        p = torch.from_numpy(mixes["mix_" + arm])
        k = choose_lane(p, m, noise)
        if arm == "fixed":
            k.zero_()
        if choices[arm] != digits(k):
            raise ValueError("Changed policy")
        z = torch.tensor(
            [effect(lookup(i // 24, str(j)), 10 + j) for i, j in enumerate(k.tolist())],
            dtype=torch.bool,
        )
        scores[arm] = posterior(p, m, anchor, k, z, noise)
        if arm == "internal":
            before = (1 - p) * m[:, 0] + p * m[:, 1]
            scores["before"] = torch.where(anchor, 1 - before, before)
            upper = torch.from_numpy(mixes["mix_upper"])
            scores["upperAtInternal"] = posterior(upper, m, anchor, k, z, noise)
    return {k: decision(v) for k, v in scores.items()}, {
        k: v.numpy() for k, v in scores.items()
    }


def summarize(private, policy, rows, targets, choices, predictions):
    lane, y = (x.numpy() for x in labels(rows, targets, train=False))
    summary = {}
    for seed in SEEDS:
        q = {k: private[seed + "_" + k] for k in ARMS}
        if {k: decision(v) for k, v in q.items()} != predictions[seed]:
            raise ValueError("Unreproducible decisions")

        def field(name, seed=seed):
            return policy[seed + "_" + name]

        def matches(a, b, key=field, scores=q, actions=choices[seed]):
            return (
                key("mix_" + a).tobytes() == key("mix_" + b).tobytes()
                and scores[a].tobytes() == scores[b].tobytes()
                and actions[a] == actions[b]
            )

        restored = matches("restored", "internal") and all(
            np.array_equal(field("restored_" + k), field("internal_" + k))
            for k in ("stopHash", "endHash", "near", "far")
        )
        withdrawn = matches("withdrawn", "uniform") and all(
            not field("withdrawn_" + k).any()
            for k in ("stopChange", "endChange", "near", "far")
        )
        data = {
            "brier": {k: float(((v - y) ** 2).mean()) for k, v in q.items()},
            "restored": restored,
            "withdrawn": withdrawn,
            "generalIdentity": bool(policy["generalIdentity"].all()),
            "tokensPerPanel": int(policy["lengths"][48:].sum()) * 64,
            "minDistance": int(policy["distance"].min()),
            "maxDistance": int(policy["distance"].max()),
            "maxFoldReadError": float(
                np.abs(field("internal_far") - field("folded_far")).max()
            ),
            "maxFoldLaneError": float(
                np.abs(field("mix_internal") - field("mix_folded")).max()
            ),
            "maxFoldScoreError": float(np.abs(q["internal"] - q["folded"]).max()),
            "editedStopChunks": int(
                np.any(
                    field("edited_stopHash") != field("internal_stopHash"), axis=1
                ).sum()
            ),
            "editedEndChunks": int(
                np.any(
                    field("edited_endHash") != field("internal_endHash"), axis=1
                ).sum()
            ),
            "changedFromEdited": int(
                np.any(field("internal_far") != field("edited_far"), axis=1).sum()
            ),
        }
        for arm in CHOICE_ARMS:
            p = field("mix_" + arm)
            data[arm + "LaneBrier"] = float(((p - lane) ** 2).mean())
            if arm not in (
                "direct",
                "linear",
                "joint",
                "fixed",
                "uniform",
                "upper",
                "folded",
            ):
                for k in ("stopChange", "endChange"):
                    data[arm + k] = int(field(arm + "_" + k).sum())
                for k in ("stopL1", "endL1"):
                    data[arm + k] = float(field(arm + "_" + k).mean())
        for name in ("text", "linearText"):
            prob = field(name)
            actual = np.tile(np.repeat(np.arange(3), 2), len(prob) // 6)
            for k, tag in enumerate(("Archive", "Preview", "Unspecified")):
                group = actual == k
                data[name + tag] = int((prob[group].argmax(-1) == k).sum())
            data[name + "Correct"] = int((prob.argmax(-1) == actual).sum())
            data[name + "ExplicitAsUnspecified"] = int(
                (prob[actual != 2].argmax(-1) == 2).sum()
            )
        summary[seed] = data
    return summary

"""Single-observation policies for conditional retrieval, on sealed Dory projections."""

import numpy as np
import rtm_repair_memodaydory_scope_native as native
import torch
from rtm_repair_memodaydory_scope_grade import ARMS, CHOICE_ARMS, SEEDS
from torch import nn

D = torch.float64


def effect(pair, u):
    if len(pair) != 2 or any(
        row[:2] != [u, j] or len(row) != 3 or row[2] not in (0, 1)
        for j, row in enumerate(pair)
    ):
        raise ValueError("Invalid setting pair")
    return pair[0][2] ^ pair[1][2]


def history(rows):
    old = torch.tensor(
        [
            [
                [effect(p, 5 * s + k) for k, p in enumerate(lane)]
                for s, lane in enumerate(row["old"])
            ]
            for row in rows
        ],
        dtype=D,
    )
    if old.shape != (len(rows), 2, 5) or any(
        row["anchor"][:2] != [99, 0] or row["anchor"][2] not in (0, 1) for row in rows
    ):
        raise ValueError("Malformed histories")
    anchor = torch.tensor([r["anchor"][2] for r in rows], dtype=torch.bool)
    count = old.sum(-1)
    signed = (2 * count - 5) / 5
    side = torch.tensor([-1.0, 1.0], dtype=D).expand_as(count)
    x = torch.stack(
        [side, signed, signed.abs(), 2 * old[:, :, -1] - 1, side * signed], -1
    )
    return x, (count + 1) / 7, anchor


def labels(targets):
    return (
        torch.tensor(targets, dtype=D)
        .reshape(-1, 1, 2, 1)
        .expand(-1, 3, -1, 2)
        .reshape(-1)
    )


def update(m, observed):
    return torch.where(observed, 4 * m / (1 + 3 * m), m / (4 - 3 * m))


def mix(p, m, anchor):
    a, b = m.unbind(-1)
    q = (1 - p) * a + p * b
    return torch.where(anchor, 1 - q, q)


def information(p, m):
    # Integer product keeps complementary priors exactly tied.
    k = (7 * m).round()
    z = k * (7 - k)
    gain = 9 * z.square() / (49 * (196 + 9 * z))
    g = gain * torch.stack([1 - p, p], -1).square()
    return (g[:, 1] > g[:, 0]).long()


def branches(rows, observations):
    _, m, anchor = history(rows)
    obs = torch.tensor(
        [[effect(pair, 10 + k) for k, pair in enumerate(row)] for row in observations],
        dtype=torch.bool,
    )
    if obs.shape != m.shape:
        raise ValueError("Training requires separate observations per lane")
    posterior = update(m, obs)
    variants = [m]
    for k in range(2):
        v = m.clone()
        v[:, k] = posterior[:, k]
        variants.append(v)
    return torch.stack(variants, 1).repeat_interleave(12, 0), anchor.repeat_interleave(
        12
    )[:, None]


class Panel:
    """Keep world-only features and text-only features separate until the read."""

    def __init__(self, data, rows):
        self.data = data
        self.x, self.m, self.anchor = history(rows)
        n = len(data["q"])
        if n % 12 or len(rows) * 12 != 18 * n:
            raise ValueError("Wrong panel")
        self.index = torch.arange(n).reshape(-1, 1, 12).expand(-1, 18, -1).flatten()
        self.d = data["q"].shape[-1]
        blank = torch.zeros((n, 2, 4, self.d), dtype=D)
        self.out, self.att = native.forward(data, torch.arange(n), blank, blank)
        self.text = torch.cat(
            [v.double().flatten(1) for v in (data["q"], self.out, self.att)], 1
        )


def rms(x):
    return x.double().square().mean((0, 1, 3), keepdim=True).sqrt().clamp_min(1e-8)


class Writer(nn.Module):
    def __init__(self, train):
        super().__init__()
        self.write = nn.Sequential(
            nn.Linear(5, 32), nn.Tanh(), nn.Linear(32, 8 * train.d), nn.Tanh()
        )
        self.read = nn.Linear(4 * train.d + 8, 1)
        for name in ("key", "value"):
            self.register_buffer(name, rms(train.data["marker_" + name]))

    def forward(self, panel, arm="folded"):
        x = panel.x
        if arm == "neutralHistory":
            x = x.clone()
            x[:, :, 1:] = 0
        key, value = self.write(x).reshape(len(x), 2, 2, 4, panel.d).unbind(2)
        if arm == "swap":
            key, value = key.flip(1), value.flip(1)
        scale = -2 if arm == "reverse" else 2
        dk = (0 if arm in ("zero", "noKey") else scale) * self.key * key
        dv = (0 if arm in ("zero", "noValue") else scale) * self.value * value
        dk, dv = (z.repeat_interleave(12, 0) for z in (dk, dv))
        if arm == "internal":
            chunks = [
                native.forward(panel.data, i, k, v, folded=False)
                for i, k, v in zip(
                    panel.index.split(48), dk.split(48), dv.split(48), strict=True
                )
            ]
            y, a = (torch.cat(z) for z in zip(*chunks, strict=True))
        else:
            y, a = native.forward(panel.data, panel.index, dk, dv)
        delta = (y - panel.out[panel.index]) / self.value
        shift = a - panel.att[panel.index]
        features = torch.cat([z.mean(1).flatten(1) for z in (delta.tanh(), shift)], 1)
        return self.read(features).flatten().sigmoid(), shift


class Direct(nn.Module):
    def __init__(self, train, linear):
        super().__init__()
        self.register_buffer("center", train.text.mean(0))
        self.register_buffer("sd", train.text.std(0, unbiased=False).clamp_min(1e-6))
        width = len(self.sd) + 10
        self.read = (
            nn.Linear(width, 1)
            if linear
            else nn.Sequential(nn.Linear(width, 32), nn.Tanh(), nn.Linear(32, 1))
        )

    def forward(self, panel):
        features = ((panel.text - self.center) / self.sd)[panel.index]
        joined = torch.cat((features, panel.x.flatten(1).repeat_interleave(12, 0)), 1)
        return self.read(joined).flatten().sigmoid(), None


def train(panel, rows, observations, targets, seed, arm):
    torch.manual_seed(seed)
    model = (
        Writer(panel) if arm == "internal" else Direct(panel, arm == "linear")
    ).double()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.01)
    priors, anchor = branches(rows, observations)
    y = labels(targets)[:, None].expand(-1, 3)
    for _ in range(48):
        optimizer.zero_grad(set_to_none=True)
        p, _ = model(panel)
        loss = nn.functional.binary_cross_entropy(mix(p[:, None], priors, anchor), y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    return model.eval()


def digits(bits):
    return "".join(map(str, bits.long().tolist()))


@torch.no_grad()
def choose(panel, models):
    m = panel.m.repeat_interleave(12, 0)
    ps = {}
    raw = {}
    actions = {}
    for arm in CHOICE_ARMS:
        if arm == "uniform":
            p = torch.full((len(m),), 0.5, dtype=D)
        elif arm == "fixed":
            p = ps["internal"]
        elif arm == "upper":
            p = torch.tensor([0, 0, 1, 1], dtype=D).repeat(len(m) // 4)
        elif arm in ("direct", "linear"):
            p, _ = models[arm](panel)
        else:
            p, delta = models["internal"](panel, arm)
            if arm in ("internal", "folded"):
                raw["shift_" + arm] = delta.numpy()
        k = information(p, m)
        if arm == "fixed":
            k.zero_()
        actions[arm] = digits(k)
        ps[arm] = p
        raw["mix_" + arm] = p.numpy()
    return actions, raw


def decision(q):
    # Resolve representational error on exact quarter boundaries.
    q = torch.as_tensor(q, dtype=D)
    rounded = (4 * q).round() / 4
    q = torch.where((q - rounded).abs() < 1e-14, rounded, q)
    if not torch.isfinite(q).all() or (q < 0).any() or (q > 1).any():
        raise ValueError("Invalid probability")
    return {"bits": digits(q > 0.5), "defer": digits((q >= 0.25) & (q <= 0.75))}


def read_one(m, anchor, p, actions, ledger):
    updated = m.clone()
    for i, k in enumerate(actions):
        if len(ledger[i]) == 2:
            arm = int(k)
            z = effect(ledger[i], 10 + arm)
            prior = m[i, arm]
            updated[i, arm] = (
                4 * prior / (1 + 3 * prior) if z else prior / (4 - 3 * prior)
            )
        elif len(ledger[i]) > 1:
            raise ValueError("One observation only")
    return mix(p, updated, anchor)


def forecast(rows, raw, choices, lookup):
    _, m, anchor = history(rows)
    m = m.repeat_interleave(12, 0)
    anchor = anchor.repeat_interleave(12)
    scores = {}
    for arm in CHOICE_ARMS:
        p = torch.from_numpy(raw["mix_" + arm])
        k = choices[arm]
        if k != ("0" * len(m) if arm == "fixed" else digits(information(p, m))):
            raise ValueError("Mismatch between policy and sealed action")
        ledger = [[list(row) for row in lookup(i // 12, s)] for i, s in enumerate(k)]
        scores[arm] = read_one(m, anchor, p, k, ledger)
        if arm == "internal":
            scores["upperAtInternal"] = read_one(
                m, anchor, torch.from_numpy(raw["mix_upper"]), k, ledger
            )
            scores["before"] = mix(p, m, anchor)
            saved = [list(pair[1]) for pair in ledger]
            for pair in ledger:
                pair[1][-1] ^= 1
            scores["edited"] = read_one(m, anchor, p, k, ledger)
            for pair in ledger:
                pair.pop()
            scores["withdrawn"] = read_one(m, anchor, p, k, ledger)
            for pair, entry in zip(ledger, saved, strict=True):
                pair.append(entry)
            scores["restored"] = read_one(m, anchor, p, k, ledger)
    return {k: decision(v) for k, v in scores.items()}, {
        k: v.numpy() for k, v in scores.items()
    }


def summarize(raw, targets, predictions, choices, policy):
    y = labels(targets).numpy()
    report = {}
    for seed in SEEDS:
        scores = {k: raw[f"{seed}_{k}"] for k in ARMS}
        if {k: decision(v) for k, v in scores.items()} != predictions[seed]:
            raise ValueError("Private probabilities do not reproduce public records")
        q = policy[f"{seed}_mix_internal"]
        shifts = policy[f"{seed}_shift_internal"]
        if any(
            digits(
                information(
                    torch.from_numpy(policy[f"{seed}_mix_" + k]),
                    torch.from_numpy(policy["priors"]),
                )
            )
            != choices[seed][k]
            for k in CHOICE_ARMS
            if k != "fixed"
        ):
            raise ValueError("Policy drift")
        report[seed] = {
            "restored": scores["restored"].tobytes() == scores["internal"].tobytes(),
            "withdrawn": scores["withdrawn"].tobytes() == scores["before"].tobytes(),
            "generalIdentity": bool(policy["generalIdentity"].all()),
            "tokensPerPanel": int(policy["lengths"][96:].sum()) * 18,
            "brier": {k: float(((v - y) ** 2).mean()) for k, v in scores.items()},
            "maxFoldedProbabilityError": float(
                abs(scores["internal"] - scores["folded"]).max()
            ),
            "maxFoldedReadError": float(abs(q - policy[f"{seed}_mix_folded"]).max()),
            "meanAbsoluteAttentionShift": float(abs(shifts).mean()),
            "maxFoldedAttentionError": float(
                abs(shifts - policy[f"{seed}_shift_folded"]).max()
            ),
            "conditionOrder": int(
                (q.reshape(-1, 2, 2)[:, 1, :] > q.reshape(-1, 2, 2)[:, 0, :]).sum()
            ),
            "conditionMatches": {
                k: int(
                    (
                        (policy[f"{seed}_mix_" + k] > 0.5)
                        == np.tile([0, 0, 1, 1], len(y) // 4)
                    ).sum()
                )
                for k in CHOICE_ARMS
            },
        }
    return report

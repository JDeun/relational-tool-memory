"""An unlabeled mixture of four causes, with six subhypotheses for delayed effects."""

import json

import numpy as np
import torch
from rtm_repair_memodaydory_blueheathfinch import transition
from rtm_repair_memodaydory_freshcoastwren import GROUP, Joint, joint_loss, visible
from rtm_repair_memodaydory_redwoodmeadowjay import (
    Endpoint,
    Filter,
    ReadOnly,
    a,
    answers,
    classify,
    clock,
    d,
    damage,
    draw,
    edges,
    features,
    g,
    initial,
    m,
    moments,
    own,
    prefix,
    prepare,
    q,
    query,
    rate,
    read,
    score,
    transfer,
    variant,
    votes,
    x,
)

SEEDS = range(306101001, 306101009)
MASS = np.array([0.25] * 3 + [1 / 24] * 6)
SIDES = np.array([-1.0, 1.0, 0.0])


def schedule(seed, k):
    return np.full(24, int(a.stream(seed, 141, 0).permutation(8)[k]) // 2)


def release(seed, k, pattern, interrupt, truth, shared, pattern_ids):
    block = 4
    turn, latest = edges(shared, k)
    first = a.stream(seed, 107, k).permutation(6)
    second = np.array([0, 1, 3, 2, 4, 5])[first]
    links = first
    cut = int(a.stream(shared, 126, k).integers(2, 24))
    gap = int(a.stream(shared, 127, k).integers(4, 13))
    rng = a.stream(shared, 71 + 2 * block, k)
    lag, orientation = int(rng.integers(3)), int(rng.integers(2))
    action = a.stream(seed, 72 + 2 * block, k)
    noon = a.stream(seed, 81 + block, k)
    rw, h, order, left, right, last, flip = [
        a.stream(seed, 20 + 8 * block + k, j) for j in range(7)
    ]
    mode = int(flip.integers(2))
    signs = []
    for n in range(24):
        if n == turn and pattern != "stable":
            links = second
        if n == latest and pattern in ("again", "return"):
            links = (
                first if pattern == "return" else np.array([0, 1, 4, 3, 2, 5])[first]
            )
        old, now = draw(rw, k % 2, links)
        past = clock.Clock.observe(old, h, (2016, 2018))
        x, y, w, b, c, _ = order.permutation(6).tolist()
        scout = clock.make(left, w, (2018, 2020), a.TRAIN, 0)
        p, q = action.integers(2, size=2).tolist()
        bits = (p, 1 - p, q)
        masked = (1, 1, 1 - (k // 2 % 2))
        options = tuple(
            g.option(right, cell, bit, u)
            for cell, bit, u in zip((b, b, c), bits, masked, strict=True)
        )
        style = int(noon.integers(2))
        final = tuple(query(last, j, style) for j in (x, y))
        keys = [(int(u), mode) for u in now]
        if truth:
            group = np.empty(6, dtype=int)
            group[links] = np.repeat(np.arange(2), 3)
            for index in (0, 2):
                cell = options[index].cell
                flag = int(masked[index] and group[w] == group[cell])
                keys[cell] = (keys[cell][0], mode ^ flag)
        s = Endpoint(ReadOnly, None, keys, scout, options, final)
        yield a.Board(k % 2, past, options, final), scout, s, bits, masked
        selected = s.calls["same"][1][0]
        signs.append(bits[selected])
        if n + 1 == cut:
            orientation ^= 1
        j = pattern_ids[n]
        prob = (
            rate(truth, (1, -1, 0)[j])
            if j < 3
            else (0.42 if n < lag else (0.06, 0.78)[orientation ^ signs[n - lag]])
        )
        if flip.random() < (0.5 if interrupt and gap <= n + 1 < gap + 9 else prob):
            mode ^= 1


def training(seed, i, k, flips, coef, pattern_ids):
    events = release(
        seed,
        k,
        q.u.KINDS[(i + k) % 4],
        (i + k) % 8 >= 4,
        x.truth(seed, k),
        seed,
        pattern_ids,
    )
    archive, logs = transfer(events, k % 2, flips)
    inputs = prefix(archive)
    bank = [Filter(archive, coef, j, verify=False) for j in ("once", "discard")]
    start = bank[0].prior()
    examples = []
    for event, idx in zip(
        events, a.stream(seed, 135, k).integers(3, size=20), strict=True
    ):
        pre = q.tools.prepare(event, x.law(k % 2), np.full((10, 2), 0.05))
        row, known = q.tools.observe(event, pre, int(idx))
        mask = np.asarray(q.bits(event)[idx], dtype=bool)
        obs = d.like(row, mask)
        pack = q.v.packet(row, known, pre[2])
        inputs.append(features(obs, row[6], False))
        z = np.array([(b.prior() * obs).sum() for b in bank])
        post = np.stack([b.advance([obs], row[6]) for b in bank])
        ans = np.stack([read(p, mask, pack) for p in post])
        tab = np.asarray(pack[2])
        ref = answers(
            torch.from_numpy(post), torch.from_numpy(mask), torch.from_numpy(tab)
        ).numpy()
        assert np.max(abs(ref - ans)) < 1e-10
        examples.append((obs, mask, tab, z, ans))
        logs.append((row, {"memory": ans[0]}))
    own.grade([logs])
    target = np.eye(4)[[row[4].index(row[1].checked) for row, _ in logs[4:]]]
    return (
        start,
        *(np.stack(z) for z in zip(*inputs, strict=True)),
        *(np.stack(z) for z in zip(*examples, strict=True)),
        target,
    )


def samples(first, coef, n, assign=schedule):
    rows = [
        training(
            first + i,
            i,
            k,
            damage(first + i, k, variant(first, k, i)),
            coef,
            assign(first + i, k),
        )
        for i in range(n)
        for k in range(8)
    ]
    return [torch.from_numpy(np.stack(z)) for z in zip(*rows, strict=True)]


def mixture_loss(data, w):
    p, e, _, obs, masks, tabs, _, _, target = data
    prior = p.new_tensor(MASS)[None, :, None, None, None]
    state = p[:, None] * prior
    strength, lag, fade = w.sigmoid() * p.new_tensor([0.8, 0.8, 0.5])
    errors = []
    for t in range(20):
        mass = state * obs[:, t, None]
        post = mass / mass.sum((1, 2, 3, 4), keepdim=True)
        y = answers(post.sum(1), masks[:, t], tabs[:, t])
        errors.append((y - target[:, t]).square().sum(1).mean())
        z = (1 - fade) * post + fade * post.sum(1, keepdim=True) * prior
        z = 0.9 * z + 0.05 * (z[:, :, :, GROUP[1]] + z[:, :, :, GROUP[2]])
        signs = e[:, t + 2 : t + 5, 40].flip(-1)
        direct = (
            strength * p.new_tensor(SIDES)[None, :, None] * p.new_tensor([1.0, -1.0])
        )
        delayed = lag * torch.cat((signs, -signs), 1)
        rho = (
            0.16
            + torch.cat(
                (direct.expand(len(p), 3, 2), delayed[:, :, None].expand(-1, -1, 2)), 1
            )[:, :, :, None, None]
        )
        state = ((1 + rho) * z + (1 - rho) * z.flip(-1)) / 2
    return torch.stack(errors).mean()


@torch.enable_grad()
def train(first, coef, n=8, assign=schedule):
    data = samples(first, coef, n, assign)
    models = {}
    curves = {}
    for key, count, lossfn in (("memory", 3, mixture_loss), ("lag", 2, joint_loss)):
        z = torch.zeros(count, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.1)
        curves[key] = []
        for _ in range(8):
            opt.zero_grad()
            loss = lossfn(data, z)
            curves[key].append(loss.item())
            loss.backward()
            opt.step()
        models[key] = z.detach().numpy().copy()
    return models, curves


def params(w):
    return np.array([0.8, 0.8, 0.5]) / (1 + np.exp(-w))


def groups(w):
    return np.r_[w[:3], w[3:].sum()]


class Mix:
    def __init__(self, p, ar, w, tag):
        self.v = MASS[:, None, None] * moments(p)
        self.scale, self.lag, self.fade = params(w)
        self.tag = tag
        self.last = [2 * int(u[2]) - 1 for u in ar[-2:]]
        self.anchor = moments(p) if tag == "readout" else None

    def see(self, row, mask, pack):
        a, b, d, c = self.v.transpose(1, 0, 2)
        e, f = row[3].T
        s, t = (e + f) / 2, (e - f) / 2
        mass = s * a + t * np.where(mask, d, b)
        u = (
            np.stack(
                [
                    mass,
                    s * b + t * np.where(mask, c, a),
                    s * d + t * np.where(mask, a, c),
                    s * c + t * np.where(mask, b, d),
                ],
                1,
            )
            / mass.sum()
        )
        total = u.sum(0)
        y = visible(total, mask).ravel() @ pack[2]
        w = u[:, 0].sum(1)
        self.belief = groups(w)
        self.evidence = mass.sum()
        if self.tag == "readout":
            _, self.anchor, _, _ = transition(self.anchor, row, mask, pack)
            total = self.anchor
            v = w[:, None, None] * total
            decay = True
        else:
            if self.tag == "erase":
                u = w[:, None, None] * total
            if self.tag == "reset":
                u = MASS[:, None, None] * total
            v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
            decay = False
        z = (1 - self.fade) * v + self.fade * MASS[:, None, None] * v.sum(0)
        self.last = self.last[-2:] + [2 * int(row[6]) - 1]
        g = np.array(self.last[::-1])
        off = self.scale * SIDES[:, None]
        left = z[:3, 1].copy()
        right = z[:3, 2].copy()
        factor = 0.16 if decay else 1.0
        z[:3, 1] = (0.16 * left + off * right) / factor
        z[:3, 2] = (0.16 * right + off * left) / factor
        z[3:, 1:3] *= ((0.16 + self.lag * np.r_[g, -g]) / factor)[:, None, None]
        self.v = z
        return y

    def snap(self, y):
        return (self.v.tobytes(), y.tobytes(), tuple(self.last), self.belief.tobytes())


class Exact:
    def __init__(self, p, ar, w):
        self.p = MASS[:, None, None, None] * p
        self.scale, self.lag, self.fade = params(w)
        self.history = [2 * int(t[2]) - 1 for t in ar]

    def see(self, row, mask, pack):
        z = self.p * d.like(row, mask)[None]
        z /= z.sum()
        y = read(z.sum(0), mask, pack)
        self.belief = groups(z.sum((1, 2, 3)))
        step = np.eye(9) * (1 - self.fade) + self.fade * MASS[:, None]
        u = np.einsum("ij,jhgm->ihgm", step, z)
        v = 0.9 * u + 0.05 * (u[:, :, GROUP[1]] + u[:, :, GROUP[2]])
        self.history.append(2 * int(row[6]) - 1)
        f = np.array(
            [[0.42 - 0.5 * self.scale * s, 0.42 + 0.5 * self.scale * s] for s in SIDES]
            + [
                [0.42 - 0.5 * self.lag * i * self.history[-1 - j]] * 2
                for i in (1, -1)
                for j in range(3)
            ]
        )[:, :, None, None]
        self.p = (1 - f) * v + f * v[..., ::-1]
        return y


def replay(ar, coef, models, certain, entries):
    b = Mix(initial(ar, coef, certain), ar, models["memory"], "memory")
    return [b.snap(b.see(*e[:3])) for e in entries]


def evaluate(prob, labels):
    actual = np.eye(4)[labels]
    guess = [q.rank(z) for z in prob]
    mat = np.zeros((4, 4), int)
    np.add.at(mat, (labels, guess), 1)
    return {
        "matrix": mat.tolist(),
        "brier": float(((np.asarray(prob) - actual) ** 2).sum()),
    }


def run(seed, k, kind, interrupt, coef, flips, models, assign=schedule):
    pattern = assign(seed, k)
    events = release(seed, k, kind, interrupt, x.truth(seed, k), seed, pattern)
    ar, logs = transfer(events, k % 2, flips)
    p = initial(ar, coef)
    bank = {
        tag: Mix(p, ar, models["memory"], tag)
        for tag in ("memory", "erase", "reset", "readout")
    }
    bank["lag"] = Joint(p, ar, models["lag"], "memory")
    b = bank["memory"]
    fixed = moments(p)
    ref = Exact(p, ar, models["memory"])
    entries = []
    prob = []
    error = nll = 0.0
    for event in events:
        pre = prepare(event, x.law(k % 2))
        masks = q.bits(event)
        pred, _ = votes(fixed, masks, pre)
        i = q.rank(pred.max(2).sum(1))
        row, known = q.tools.observe(event, pre, i)
        mask = masks[i]
        pack = q.v.packet(row, known, pre[2])
        pred = {tag: g.see(row, mask, pack) for tag, g in bank.items()}
        pred["fixed"], fixed, _, _ = transition(fixed, row, mask, pack)
        pred["direct"] = ref.see(row, mask, pack)
        y = pred["memory"]
        error = max(
            error,
            float(abs(pred["direct"] - y).max()),
            float(abs(b.v - np.stack([moments(z) for z in ref.p])).max()),
            float(abs(b.belief - ref.belief).max()),
        )
        assert q.rank(y) == q.rank(pred["direct"]) and error < 1e-10
        prob.append(b.belief)
        nll -= float(np.log(b.evidence))
        entries.append((row, mask, pack, pred, b.snap(y)))
    out, _rows = score([(logs, entries)], {k: (0, k) for k in entries[0][3]})
    labels = pattern[3:23]
    clean = [(u, y ^ int(f), b) for (u, y, b), f in zip(ar, flips, strict=True)]
    before = [e[4] for e in entries]
    good = replay(clean, coef, models, True, entries)
    assert before == replay(ar, coef, models, False, entries) and good == replay(
        clean, coef, models, True, entries
    )
    changes = sum(
        q.rank(np.frombuffer(u[1])) != q.rank(np.frombuffer(v[1]))
        for u, v in zip(before, good, strict=True)
    )
    out.update(
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=classify(flips),
        error=error,
        revised=changes,
        mixed=evaluate(prob, labels),
        cause=int(labels[0]),
        nll=nll,
    )
    return out


def study(seeds):
    first = seeds[0]
    fit = m.fit(first + 50000)
    models, curves = train(first + 60000, fit[1])
    batches = [
        [
            run(
                first + i,
                k,
                q.u.KINDS[(i + k) % 4],
                (i + k) % 8 >= 4,
                fit[1],
                damage(first + i, k, variant(first, k, i)),
                models,
            )
            for k in range(8)
        ]
        for i in range(8)
    ]
    return {
        "version": a.version(),
        "batches": batches,
        "fit": [v.tolist() for v in fit],
        "curves": curves,
        "weights": {k: w.tolist() for k, w in models.items()},
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""Test confirmation on the source state, using the adjoint of one observation."""

import json

import rtm_repair_memodaydory_ashpoolthrush as prev
import torch
from rtm_repair_memodaydory_plumstonecurlew import (
    advance476,
    bank476,
    choose476,
    close,
    cost,
    expanded474,
    fingerprint,
    fit,
    flat476,
    init,
    prior469,
    project,
    rank,
    read476,
    run_study475,
    step,
)

SEEDS = range(450101001, 450101009)


def index477(mask):
    a = torch.arange(20).view(1, 10, 2).expand(len(mask), 10, 2)
    return torch.stack((a, torch.where(mask[:, :, None], a.flip(2), a)), 1)


def reduce477(idx, x):
    return x.new_zeros((len(x), 20)).scatter_add_(1, idx.flatten(1), x.flatten(1))


def pull477(f, ab, rates, g):
    u, v, r = rates.T
    phase = f.new_zeros(len(f), 2, 10)
    phase[:, :, step.K] = ab
    a = (phase[:, 0] * u[:, None])[:, None, :, None, None]
    b = (phase[:, 1] * v[:, None])[:, None, :, None, None]
    # The composition of two involutions need not be its own inverse.
    fg = f[:, :, step.G]
    fs = f[:, :, step.S]
    h = (1 - a - b) * f + (a + 0.5 * b) * fg + 0.5 * b * fs[:, :, step.G]
    d = 0.9 * f + 0.05 * (fg + fs)
    mix = g[:, None, None, None, None]
    t = mix * h + (1 - mix) * d
    return t + r[:, None, None, None, None] * (t.flip(3) - t)


def adjoint477(v, idx, mask, tab, obs):
    x, ab, rates, g = v
    desc = index477(mask)
    f = tab[torch.arange(len(x))[:, None, None, None], desc] * obs[..., None]
    a = pull477(f, ab, rates, g) * x[..., None]
    return x.new_zeros((len(x), 20, 4)).scatter_add_(
        1, idx.flatten(1)[:, :, None].expand(-1, -1, 4), a.flatten(1, 3)
    )


def forward477(v, reset, idx, mask, tab, obs):
    x, table, rates, g = v
    split = x[:, None] * (idx[:, None] == torch.arange(20)[None, :, None, None, None])
    z, _ = expanded474(split, table, reset, rates, g)
    z = project((z * obs[:, None, :, step.LABEL]).flatten(0, 1))
    return read476(
        z, mask.repeat_interleave(20, 0), tab.repeat_interleave(20, 0), True
    ).view(len(x), 20, 4)


def safe477(x):
    return torch.where(x > 0, x, 1.0)


def prepare477(bank, dense=False):
    reset, seq = bank
    items = {}
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, out) in enumerate(seq):
        ids = torch.where((event >= 0) & (t == event + 1))[0]
        if not len(ids):
            continue
        last = seq[t - 1]
        idx = index477(last[1][ids])
        v = tuple(r[ids] for r in last[7][0])
        m, n, h = [reduce477(idx, b[0][ids]) for b in last[7]]
        args = idx, mask[ids], tab[ids], obs[ids]
        joint = forward477(v, reset[ids], *args) if dense else adjoint477(v, *args)
        a = joint.sum(2)
        norm = z[ids, :1]
        close(a.sum(1), norm[:, 0])
        close(joint.sum(1) / norm, out[ids, 0])
        valid = (a > 0) & (m > 0)
        ratio = safe477(a) / safe477(m * norm)
        tv = 0.5 * (joint / safe477(a)[:, :, None] - out[ids, :1]).abs().sum(2)
        f = torch.stack(
            (prev.signal476(m, n), prev.signal476(m, h), ratio.log().tanh(), tv), 2
        )
        f = torch.where(valid[:, :, None], f, 0.0)
        items[t] = (ids, v, idx, f, valid, ratio, joint)
    return items


def roll477(val, valid):
    # Rotate only among supported sources, in increasing effective index.
    order = torch.argsort((~valid).long(), stable=True, dim=1)
    target = (valid.long().cumsum(1) - 2) % valid.sum(1, keepdim=True).clamp_min(1)
    return torch.where(valid, val.gather(1, order.gather(1, target)), 0.0)


def network477(f, w):
    b = w[40:50]
    h = (f @ w[:40].view(4, 10) + b).tanh() - b.tanh()
    return 2 * (h @ w[50:]).tanh()


def scale_a477(f, valid, ratio, w, role):
    if role == "roll":
        f = f.clone()
        f[:, :, 2] = roll477(f[:, :, 2], valid)
    if role in ("omit", "prior", "only"):
        f = f * f.new_tensor(
            {"omit": [1, 1, 0, 1], "prior": [1, 1, 0, 0], "only": [0, 0, 1, 0]}[role]
        )
    d = network477(f, w)
    if role == "double":
        d = ratio.log()
    if role == "reverse":
        d = -d
    if role == "zero":
        d = d * 0
    return torch.where(valid, d, 0.0)


def path_a477(bank, items, coef, w, role="live", dense=False, record=False):
    reset, seq = bank
    hold = reset.new_ones(len(reset), 2, 10, 2)
    strength = reset.new_zeros(len(reset), 20)
    tags, notes, out = [], [], []
    previous = None
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, outs) in enumerate(seq):
        active = (event >= 0) & (t >= event + 2)
        v = branches[0]
        cur, ans = v, outs[:, 0]
        if active.any():
            if role == "held":
                val = read476(prev.scale476(v[0] * hold), mask, tab, dense)
            else:
                assert previous is not None
                tmp, _ = advance476(previous, reset, coef, sign, obs, dense)
                cur = choose476(active, tmp, v)
                val = read476(cur[0], mask, tab, dense)
            ans = torch.where(active[:, None], val, ans)
        out.append(ans)
        if t in items:
            ids, last, idx, f, valid, ratio, joint = items[t]
            d = scale_a477(f, valid, ratio, w, role)
            strength = strength.index_copy(0, ids, d)
            gain = d.exp().gather(1, idx.flatten(1)).view_as(last[0])
            src = (prev.scale476(last[0] * gain), *last[1:])
            revised, _ = advance476(src, reset[ids], coef, sign[ids], obs[ids], dense)
            if record:
                check = (joint * d.exp()[:, :, None]).sum(1)
                close(
                    prev.scale476(check),
                    read476(revised[0], mask[ids], tab[ids], dense),
                )
            baseline = v[0][ids]
            hold = hold.index_copy(
                0, ids, torch.where(baseline > 0, revised[0] / safe477(baseline), 1.0)
            )
            if role != "held":
                cur = tuple(
                    x.index_copy(0, ids, y) for x, y in zip(cur, revised, strict=True)
                )
        if role == "cut":
            cur = choose476(active & (t == event + 2), v, cur)
        previous = cur
        if record:
            assert cur[0].min() >= -1.0e-12
            close(cur[0].flatten(1).sum(1), torch.ones_like(e))
            note = torch.cat(
                (
                    flat476(cur, dense),
                    e[:, None],
                    event[:, None],
                    z,
                    strength,
                    hold.flatten(1),
                ),
                1,
            )
            notes.append(note)
            tags.append(
                fingerprint(
                    note, onset, reset, ans, *[flat476(b, dense) for b in branches]
                )
            )
    return torch.stack(out, 1), tags, torch.stack(notes, 1) if record else None


FITS = ("live", "held", "omit", "prior", "only", "first", "last")
ROLES = (
    "held",
    "omit",
    "prior",
    "only",
    "roll",
    "double",
    "reverse",
    "cut",
    "zero",
    "first",
    "last",
)


def train477(batch, coef, roles, prepare, path):
    data, records, y, at = batch
    bank = bank476(data, coef, prior469(records, coef), at)
    items = prepare(bank)
    event = bank[1][-1][4]
    mask = (event[:, None] >= 0) & (torch.arange(20)[None, :] >= event[:, None] + 2)
    n = mask.sum(1)
    fitted, diary = {}, {}
    for role in roles:

        def objective(w, mode=role):
            use = n > 0
            if mode in ("first", "last"):
                half = torch.arange(len(n)) < len(n) // 2
                use = use & (half if mode == "first" else ~half)
            p = path(bank, items, coef, w, mode)[0]
            return (
                ((cost(p, y) * mask).sum(1) / n.clamp_min(1)) * use
            ).sum() / use.sum().clamp_min(1) + w.sum() * 0

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary, event.tolist()


def fit_a477(batch, coef):
    return prev.fit_c476(batch, coef), *train477(
        batch, coef, FITS, prepare477, path_a477
    )


def research_a477(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary, training_events = trained
    info, previous = prev.research_c476(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["signed476"] = pred.pop("switch")
    pred["signed_check476"] = pred.pop("switch_check")
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        bank = bank476(data, coef, origin, at)
        items = prepare477(bank)
        path, tags, log = path_a477(bank, items, coef, w, record=True)
        full = bank476(data, coef, origin, at, dense=True)
        separate = prepare477(full, True)
        assert set(items) == set(separate)
        for t in items:
            for k in (3, 5, 6):
                errors.append(close(items[t][k], separate[t][k]))
        ref, _, dense = path_a477(full, separate, coef, w, dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        event = bank[1][-1][4]
        if controls:
            info.update(
                method="source",
                source_log=log.tolist(),
                source_tags=tags,
                source_weights={k: v.tolist() for k, v in fitted.items()},
                source_training=diary,
                source_train_events=training_events,
                source_events=event.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            assert event.tolist() == info["signed_events"]
            base = pred["conditional473"]
            tm = torch.arange(20)[None] - event[:, None]
            active = (event[:, None] >= 0) & (tm >= 2)
            errors.append(close(path[~active], base[~active]))
            for role in ROLES:
                par = fitted[role] if role in ("first", "last") else w
                ans = path_a477(bank, items, coef, par, role)[0]
                pred[role + "_a477"] = ans
                errors.append(close(ans[~active], base[~active]))
                if role == "cut":
                    errors.append(
                        close(
                            ans,
                            torch.where((active & (tm == 2))[:, :, None], path, base),
                        )
                    )
                if role == "zero":
                    errors.append(close(ans, base))
                if role in fitted and role not in ("first", "last"):
                    alt = path_a477(bank, items, coef, fitted[role], role)[0]
                    pred["fit" + role + "_a477"] = alt
                    errors.append(close(alt[~active], base[~active]))
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                data_short = step.a.prefix471(data, ids, size)
                prefix = bank476(data_short, coef, origin, known, size)
                short = path_a477(prefix, prepare477(prefix), coef, w, record=True)
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[2], log[:, :size])
                )
        return path, tags, log, event

    result = build(public, True)

    def repair(records):
        rank(previous(records))
        clean = [step.a.flip(x[0], x[1]) for x in records]
        fixed = build(clean, False)
        for src, original in ((public, result), (clean, fixed)):
            replay = build(src, False)
            assert original[1] == replay[1] and all(
                torch.equal(original[k], replay[k]) for k in (0, 2, 3)
            )
        info["source_restored"] = fixed[1]
        info["source_corrected"] = fixed[3].tolist()
        assert info["source_corrected"] == info["signed_corrected"]
        return fixed[0]

    return info, repair


def study(seeds):
    return run_study475(seeds, research_a477, fit_a477)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

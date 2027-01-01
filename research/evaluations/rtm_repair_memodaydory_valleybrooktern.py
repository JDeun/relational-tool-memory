"""Conserve observed source probabilities and rule confidence separately."""

import json

import rtm_repair_memodaydory_cedarmarshswift as prev
import torch
from rtm_repair_memodaydory_ashpoolthrush import scale476
from rtm_repair_memodaydory_cedarmarshswift import (
    advance476,
    bank476,
    choose476,
    close,
    expanded474,
    fingerprint,
    flat476,
    network477,
    prepare477,
    prior469,
    project,
    rank,
    read476,
    roll477,
    run_study475,
    safe477,
    step,
    train477,
)

SEEDS = range(450301001, 450301009)


def prepare_b477(bank, dense=False):
    reset, seq = bank
    items = prepare477(bank, dense)
    for t, item in items.items():
        ids, v, idx, _f, valid, _ratio, joint = item
        x, table, rates, g = v
        obs = seq[t][3][ids]
        if dense:
            src = x[:, None] * (
                idx[:, None] == torch.arange(20)[None, :, None, None, None]
            )
            _, hi = expanded474(src, table, reset[ids], rates, g)
            h = (hi * obs[:, None, :, step.LABEL]).flatten(2).sum(2)
        else:
            rev = prev.pull477(obs[..., None], table, rates, torch.ones_like(g))
            h = prev.reduce477(idx, rev[..., 0] * x)
        a = joint.sum(2)
        p = a / a.sum(1, keepdim=True)
        l = torch.where(valid, g[:, None] * h / safe477(a), 0.0)
        assert l.min() >= -1.0e-10 and l.max() <= 1.0 + 1.0e-10
        l = l.clamp(0.0, 1.0)
        close(0.05 + 0.9 * (p * l).sum(1), seq[t][7][0][3][ids])
        items[t] = (*item, p, l)
    return items


def factors477(a, p, l, free):
    weights = p * l * (1 - l)
    total = weights.sum(1, keepdim=True)
    mu = (a * weights).sum(1, keepdim=True) / safe477(total)
    shift = torch.where((p > 0) & (total > 0), 0.5 * (a if free else a - mu), 0.0)
    return 1 + (1 - l) * shift, 1 - l * shift


def transport477(state, reset, coef, sign, obs, idx, hi, lo, dense):
    x, table, rates, g = state

    def push(q):
        return x * q.gather(1, idx.flatten(1)).view_as(x)

    if dense:
        dh = expanded474(push(hi)[:, None], table, reset, rates, torch.ones_like(g))[0][
            :, 0
        ]
        dl = expanded474(push(lo)[:, None], table, reset, rates, torch.zeros_like(g))[
            0
        ][:, 0]
        raw = g[:, None, None, None] * dh + (1 - g[:, None, None, None]) * dl
        w = raw * obs[:, :, step.LABEL]
        before = project(scale476(raw))
        post = project(scale476(w))
        ab = torch.where(
            post.sum((1, 3))[:, None, step.LABEL, None] > 0, step.return_table(w), reset
        )
        signal = (dh * obs[:, :, step.LABEL]).flatten(1).sum(1)
    else:
        dh, _, left, mid = step.distribute473(push(hi), table, rates)
        dl = step.distribute473(push(lo), table, rates)[1]
        y = g[:, None, None, None]
        raw = y * dh + (1 - y) * dl
        before = scale476(raw)
        w = raw * obs
        post = scale476(w)
        fallback = step.compact473(reset)
        rows = x.new_zeros(len(x), 2, 10)
        rows[:, :, step.K] = fallback
        first = (y * left + (1 - y) * dl * rows[:, 0, None, :, None]) * obs
        second = (y * mid + (1 - y) * dl * rows[:, 1, None, :, None]) * obs
        ab = step.details473(w, first, second, fallback)
        signal = (dh * obs).flatten(1).sum(1)
    norm = w.flatten(1).sum(1)
    return (
        post,
        ab,
        step.rates473(before, post, sign, coef),
        0.05 + 0.9 * g * signal / norm,
    ), norm


def path_b477(bank, items, coef, w, role="live", dense=False, record=False):
    reset, seq = bank
    hold = reset.new_ones(len(reset), 2, 10, 2)
    strength = reset.new_ones(len(reset), 40)
    tags, notes, out = [], [], []
    previous = None
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, outs) in enumerate(seq):
        active = (event >= 0) & (t >= event + 2)
        v = branches[0]
        cur, ans = v, outs[:, 0]
        if active.any():
            if role == "held":
                val = read476(scale476(v[0] * hold), mask, tab, dense)
            else:
                assert previous is not None
                tmp, _ = advance476(previous, reset, coef, sign, obs, dense)
                cur = choose476(active, tmp, v)
                if role == "fixed":
                    cur = (cur[0], *v[1:])
                val = read476(cur[0], mask, tab, dense)
            ans = torch.where(active[:, None], val, ans)
        out.append(ans)
        if t in items:
            ids, last, idx, f, valid, _ratio, _joint, p, l = items[t]
            if role == "prior":
                f = f * f.new_tensor([1.0, 1.0, 0.0, 0.0])
            a = network477(f, w).tanh()
            if role == "roll":
                a = roll477(a, valid)
            if role == "reverse":
                a = -a
            if role == "zero":
                a = 0 * a
            hi, lo = factors477(a, p, l, role == "free")
            strength = strength.index_copy(0, ids, torch.cat((hi, lo), 1))
            revised, norm = transport477(
                last, reset[ids], coef, sign[ids], obs[ids], idx, hi, lo, dense
            )
            if record:
                close(l * hi + (1 - l) * lo, torch.ones_like(l))
                close(norm, z[ids, 0])
                close(v[3][ids], revised[3])
                assert hi.min() >= 0 and lo.min() >= 0
            if role == "mass":
                revised = (v[0][ids], *revised[1:])
            if role == "fixed":
                revised = (revised[0], *(field[ids] for field in v[1:]))
            baseline = v[0][ids]
            hold = hold.index_copy(
                0, ids, torch.where(baseline > 0, revised[0] / safe477(baseline), 1.0)
            )
            if role != "held":
                cur = tuple(
                    x.index_copy(0, ids, y) for x, y in zip(cur, revised, strict=True)
                )
        if role == "fixed":
            assert all(torch.equal(r, s) for r, s in zip(cur[1:], v[1:], strict=True))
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


FITS = ("live", "held", "free", "prior", "fixed")
ROLES = ("held", "free", "prior", "fixed", "roll", "mass", "reverse", "cut", "zero")


def fit_b477(batch, coef):
    return prev.fit_a477(batch, coef), *train477(
        batch, coef, FITS, prepare_b477, path_b477
    )


def research_b477(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary, training_events = trained
    info, previous = prev.research_a477(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["source477"] = pred.pop("switch")
    pred["source_check477"] = pred.pop("switch_check")
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        bank = bank476(data, coef, origin, at)
        items = prepare_b477(bank)
        path, tags, log = path_b477(bank, items, coef, w, record=True)
        full = bank476(data, coef, origin, at, dense=True)
        separate = prepare_b477(full, True)
        assert set(items) == set(separate)
        for t in items:
            for k in (3, 5, 6, 7, 8):
                errors.append(close(items[t][k], separate[t][k]))
        ref, _, dense = path_b477(full, separate, coef, w, dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        event = bank[1][-1][4]
        if controls:
            info.update(
                method="bind",
                bind_log=log.tolist(),
                bind_tags=tags,
                bind_weights={k: v.tolist() for k, v in fitted.items()},
                bind_training=diary,
                bind_train_events=training_events,
                bind_events=event.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            assert event.tolist() == info["source_events"]
            base = pred["conditional473"]
            tm = torch.arange(20)[None] - event[:, None]
            active = (event[:, None] >= 0) & (tm >= 2)
            errors.append(close(path[~active], base[~active]))
            for role in ROLES:
                par = w
                ans = path_b477(bank, items, coef, par, role)[0]
                pred[role + "_b477"] = ans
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
                if role in fitted:
                    alt = path_b477(bank, items, coef, fitted[role], role)[0]
                    pred["fit" + role + "_b477"] = alt
                    errors.append(close(alt[~active], base[~active]))
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                data_short = step.a.prefix471(data, ids, size)
                prefix = bank476(data_short, coef, origin, known, size)
                short = path_b477(prefix, prepare_b477(prefix), coef, w, record=True)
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
        info["bind_restored"] = fixed[1]
        info["bind_corrected"] = fixed[3].tolist()
        assert info["bind_corrected"] == info["source_corrected"]
        return fixed[0]

    return info, repair


def study(seeds):
    return run_study475(seeds, research_b477, fit_b477)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

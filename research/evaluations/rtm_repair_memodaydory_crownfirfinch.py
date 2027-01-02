"""Retain every visible posterior probability while changing the phase law."""

import json

import rtm_repair_memodaydory_valleybrooktern as prev
import torch
from rtm_repair_memodaydory_ashpoolthrush import signal476
from rtm_repair_memodaydory_cedarmarshswift import (
    advance476,
    bank476,
    choose476,
    close,
    expanded474,
    fingerprint,
    flat476,
    network477,
    prior469,
    project,
    rank,
    read476,
    run_study475,
    safe477,
    step,
    train477,
)

SEEDS = range(450501001, 450501009)


def prepare_c477(bank, dense=False):
    reset, seq = bank
    items = {}
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, out) in enumerate(seq):
        ids = torch.where((event >= 0) & (t == event + 1))[0]
        if not len(ids):
            continue
        x, table, rates, g = [q[ids] for q in seq[t - 1][7][0]]
        if dense:
            whole, _ = expanded474(x[:, None], table, reset[ids], rates, g)
            before = project(whole[:, 0])
        else:
            stage, walk, _, _ = step.distribute473(x, table, rates)
            mix = g[:, None, None, None]
            before = mix * stage + (1 - mix) * walk
        u = before.sum((1, 3))
        m, n, h = [b[0][ids].sum((1, 3)) for b in branches]
        post = branches[0][0][ids]
        close(before * obs[ids] / z[ids, 0, None, None, None], post)
        effective = post[:, 0] + torch.where(
            mask[ids, :, None], post[:, 1].flip(2), post[:, 1]
        )
        joint = (effective[..., None] * tab[ids].reshape(len(ids), 10, 2, 4)).sum(2)
        close(joint.sum(1), out[ids, 0])
        tv = 0.5 * (joint / safe477(m)[..., None] - out[ids, :1]).abs().sum(2)
        f = torch.stack(
            (
                signal476(m, n),
                signal476(m, h),
                (safe477(m) / safe477(u)).log().tanh(),
                tv,
            ),
            2,
        )
        items[t] = (ids, torch.where(m[:, :, None] > 0, f, 0.0), m)
    return items


def score477(f, m, w, role):
    if role == "noverify":
        f = f * f.new_tensor([0.0, 1.0, 1.0, 1.0])
    if role == "prior":
        f = f * f.new_tensor([1.0, 1.0, 0.0, 0.0])
    d = network477(f, w)
    if role == "shared":
        d = (d * m).sum(1, keepdim=True).expand_as(m)
    if role == "reverse":
        d = -d
    if role == "zero":
        d = 0.0 * d
    if role == "roll":
        shuffled = torch.zeros_like(d)
        shuffled[:, step.K] = d[:, step.K].roll(1, 1)
        d = shuffled
    return torch.where(m > 0, d, 0.0)


def shift477(state, d, role, dense):
    x, table, rates, g = state
    first = d.exp()
    middle = first if role == "both" else (-d).exp()
    if dense:
        factor = torch.cat(
            (
                first[:, step.LABEL[:9]],
                middle[:, step.LABEL[9:18]],
                torch.ones_like(first),
            ),
            1,
        )
        raw = table * factor[:, None, :, None]
        new = raw / project(raw)[:, :, step.LABEL]
    else:
        a, b = table.unbind(1)
        u, v = first[:, step.K], middle[:, step.K]
        z = 1.0 + a * (u - 1.0) + b * (v - 1.0)
        new = torch.stack((a * u / z, b * v / z), 1)
    return x, new, rates, g


def path_c477(bank, items, coef, w, role="live", dense=False, record=False):
    reset, seq = bank
    d = reset.new_zeros(len(reset), 10)
    tags, notes, out = [], [], []
    previous = None
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, outs) in enumerate(seq):
        active = (event >= 0) & (t >= event + 2)
        v = branches[0]
        cur, ans = v, outs[:, 0]
        if active.any():
            assert previous is not None
            source = (
                shift477(seq[t - 1][7][0], d, role, dense)
                if role == "held"
                else previous
            )
            tmp, _ = advance476(source, reset, coef, sign, obs, dense)
            if role != "held":
                cur = choose476(active, tmp, v)
            val = read476(tmp[0], mask, tab, dense)
            ans = torch.where(active[:, None], val, ans)
        out.append(ans)
        if t in items:
            ids, f, m = items[t]
            delta = score477(f, m, w, role)
            d = d.index_copy(0, ids, delta)
            if role != "held":
                hit = (event >= 0) & (t == event + 1)
                cur = choose476(hit, shift477(v, d, role, dense), cur)
                if record:
                    for k in (0, 2, 3):
                        assert torch.equal(cur[k][ids], v[k][ids])
                    close(read476(cur[0][ids], mask[ids], tab[ids], dense), ans[ids])
        if role == "cut":
            cur = choose476(active & (t == event + 2), v, cur)
        previous = cur
        if record:
            assert cur[0].min() >= -1.0e-12
            close(cur[0].flatten(1).sum(1), torch.ones_like(e))
            note = torch.cat((flat476(cur, dense), e[:, None], event[:, None], z, d), 1)
            notes.append(note)
            tags.append(
                fingerprint(
                    note, onset, reset, ans, *[flat476(b, dense) for b in branches]
                )
            )
    return torch.stack(out, 1), tags, torch.stack(notes, 1) if record else None


FITS = ("live", "held", "shared", "prior", "noverify", "both")
ROLES = (
    "held",
    "shared",
    "prior",
    "noverify",
    "both",
    "roll",
    "reverse",
    "cut",
    "zero",
)


def fit_c477(batch, coef):
    return prev.fit_b477(batch, coef), *train477(
        batch, coef, FITS, prepare_c477, path_c477
    )


def research_c477(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary, training_events = trained
    info, previous = prev.research_b477(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["bind477"] = pred.pop("switch")
    pred["bind_check477"] = pred.pop("switch_check")
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        bank = bank476(data, coef, origin, at)
        items = prepare_c477(bank)
        path, tags, log = path_c477(bank, items, coef, w, record=True)
        full = bank476(data, coef, origin, at, dense=True)
        separate = prepare_c477(full, True)
        assert set(items) == set(separate)
        for t in items:
            for k in (1, 2):
                errors.append(close(items[t][k], separate[t][k]))
        ref, _, dense = path_c477(full, separate, coef, w, dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        event = bank[1][-1][4]
        if controls:
            info.update(
                method="latent",
                latent_log=log.tolist(),
                latent_tags=tags,
                latent_weights={k: v.tolist() for k, v in fitted.items()},
                latent_training=diary,
                latent_train_events=training_events,
                latent_events=event.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            assert event.tolist() == info["bind_events"]
            base = pred["conditional473"]
            tm = torch.arange(20)[None] - event[:, None]
            active = (event[:, None] >= 0) & (tm >= 2)
            errors.append(close(path[~active], base[~active]))
            for role in ROLES:
                par = w
                ans = path_c477(bank, items, coef, par, role)[0]
                pred[role + "_c477"] = ans
                errors.append(close(ans[~active], base[~active]))
                if role == "cut":
                    errors.append(
                        close(
                            ans,
                            torch.where((active & (tm == 2))[:, :, None], path, base),
                        )
                    )
                if role == "held" and active.any():
                    errors.append(
                        close(ans[active & (tm == 2)], path[active & (tm == 2)])
                    )
                if role == "zero":
                    errors.append(close(ans, base))
                if role in fitted:
                    alt = path_c477(bank, items, coef, fitted[role], role)[0]
                    pred["fit" + role + "_c477"] = alt
                    errors.append(close(alt[~active], base[~active]))
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                data_short = step.a.prefix471(data, ids, size)
                prefix = bank476(data_short, coef, origin, known, size)
                short = path_c477(prefix, prepare_c477(prefix), coef, w, record=True)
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
        info["latent_restored"] = fixed[1]
        info["latent_corrected"] = fixed[3].tolist()
        assert info["latent_corrected"] == info["bind_corrected"]
        return fixed[0]

    return info, repair


def study(seeds):
    return run_study475(seeds, research_c477, fit_c477)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

"""A second observation tests competing interpretations of a confirmation."""

import json

import rtm_repair_memodaydory_alderskyfinch as prev
import torch
from rtm_repair_memodaydory_foxtailmeadowauk import (
    close,
    cost,
    expanded474,
    fingerprint,
    fit,
    full_update474,
    init,
    prior469,
    project,
    rank,
    run_study475,
    step,
    tick,
)

SEEDS = range(448101001, 448101009)


def compact476(state, dense):
    return step.compact473(state[1]) if dense else state[1]


def flat476(state, dense):
    x, _, rates, g = state
    return torch.cat(
        (x.flatten(1), compact476(state, dense).flatten(1), rates, g[:, None]), 1
    )


def initial476(start, reset, coef, sign, obs, dense):
    raw = start * obs[:, :, step.LABEL]
    norm = raw.flatten(1).sum(1)
    post = project(raw) / norm[:, None, None, None]
    valid = post.sum((1, 3))
    table = torch.where(
        valid[:, None, step.LABEL, None] > 0, step.return_table(raw), reset
    )
    rates = step.rates473(project(start), post, sign, coef)
    return (
        post,
        table if dense else step.compact473(table),
        rates,
        norm.new_full(norm.shape, 0.5),
    ), norm


def advance476(last, reset, coef, sign, obs, dense):
    post, table, rates, g = last
    if dense:
        joint, hi = expanded474(post[:, None], table, reset, rates, g)
        norm = (joint[:, 0] * obs[:, :, step.LABEL]).flatten(1).sum(1)
        before, post, table, g = full_update474(
            joint, hi, reset, obs, post.new_zeros(len(post), 1), g
        )
    else:
        before, post, table, hi, _, norm = step.observe473(
            post, table, step.compact473(reset), rates, g, obs
        )
        g = 0.05 + 0.9 * (g * hi / norm)
    return (post, table, step.rates473(before, post, sign, coef), g), norm


def choose476(take, p, q):
    return tuple(
        torch.where(take.view(len(take), *([1] * (v.ndim - 1))), v, w)
        for v, w in zip(p, q, strict=True)
    )


def read476(x, mask, tab, dense):
    if not dense:
        return step.b.read466(x, mask, tab)
    right = torch.where(mask[:, :, None], x[:, 1].flip(2), x[:, 1])
    return ((x[:, 0] + right).flatten(1)[:, :, None] * tab).sum(1)


def bank476(data, coef, origin, at, size=20, dense=False, four=False):
    # Streams that depend only on observations are shared by all controls.
    weights, slices = origin
    start = (slices * weights[:, :, None, None, None]).sum(1)
    reset = step.return_table(start)
    ids = torch.arange(len(start))
    event = torch.full_like(at, -1)
    evidence = start.new_zeros(len(start))
    onset = evidence
    seq = []
    for t in range(size):
        sign, mask, tab, obs = tick(data, ids, t)
        basic = data[7][ids, t]
        if t == 0:
            v, zv = initial476(start, reset, coef, sign, obs, dense)
            n, zn = initial476(start, reset, coef, sign, basic, dense)
        else:
            v, zv = advance476(v, reset, coef, sign, obs, dense)
            n, zn = advance476(n, reset, coef, sign, basic, dense)
        eligible = (at >= 0) & (t > at)
        evidence = evidence + torch.where(eligible, (zv / zn).log(), 0.0)
        first = eligible & (t <= 17) & (event < 0) & (evidence < -1.0e-10)
        event = torch.where(first, t, event)
        onset = torch.where(first, evidence, onset)
        if not t:
            h, zh = v, zv
            if four:
                d, zd = n, zn
        else:
            neutral = torch.where(first[:, None, None, None], 1.0, obs)
            h, zh = advance476(h, reset, coef, sign, neutral, dense)
            if four:
                off = torch.where(first[:, None, None, None], 1.0, basic)
                d, zd = advance476(d, reset, coef, sign, off, dense)
        branches = (v, n, h, d) if four else (v, n, h)
        z = torch.stack((zv, zn, zh, zd) if four else (zv, zn, zh), 1)
        assert z.min() > 0
        outs = torch.stack(
            [read476(state[0], mask, tab, dense) for state in branches], 1
        )
        seq.append((sign, mask, tab, obs, event, evidence, onset, branches, z, outs))
    return reset, seq


def blend476(states, pi, reset, dense):
    def avg(values):
        a = torch.stack(values, 1)
        return (a * pi.view(*pi.shape, *([1] * (a.ndim - 2)))).sum(1)

    x, tables, rates, trust = zip(*states, strict=True)
    post = avg(x)
    if dense:
        joint = avg([step.uplift(y, table) for y, table in zip(x, tables, strict=True)])
        post = project(joint)
        valid = post.sum((1, 3))
        ab = torch.where(
            valid[:, None, step.LABEL, None] > 0, step.return_table(joint), reset
        )
    else:
        totals = [y.sum((1, 3))[:, None, step.K] for y in x]
        den = avg(totals)
        num = avg([t * b for t, b in zip(totals, tables, strict=True)])
        ab = torch.where(
            den > 0, num / torch.where(den > 0, den, 1.0), step.compact473(reset)
        )
    return post, ab, avg(rates), avg(trust)


def features_a476(onset, z, branches, role):
    v, n, h = z[:, :3].unbind(1)
    return torch.stack((-onset, (h / v).log(), (n / h).log()), 1).tanh()


def policy476(f, w, role):
    if role == "reverse":
        f = -f
    h = (f @ w[:30].reshape(3, 10) + w[30:40]).tanh()
    logits = torch.cat((h.new_zeros(len(h), 1), h @ w[40:].reshape(10, 2) - 2.0), 1)
    if role == "uniform":
        logits = torch.zeros_like(logits)
    if role in ("nov", "non", "noh"):
        logits = logits.masked_fill(
            torch.arange(3) == ("nov", "non", "noh").index(role), -torch.inf
        )
    return logits.softmax(1)


def path476(
    bank,
    coef,
    w,
    features=features_a476,
    role="live",
    dense=False,
    record=False,
    policy=policy476,
    blend=blend476,
):
    reset, seq = bank
    tags, notes, out = [], [], []
    pi = reset.new_zeros(len(reset), 3)
    pi[:, 0] = 1.0
    previous = None
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, outs) in enumerate(seq):
        hit = (event >= 0) & (t == event + 1)
        active = (event >= 0) & (t >= event + 2)
        f = features(onset, z, branches, role)
        pi = torch.where(hit[:, None], policy(f, w, role), pi)
        cur = branches[0]
        ans = outs[:, 0]
        if active.any():
            if role == "update":
                tmp = pi * z[:, :3]
                pi = torch.where(active[:, None], tmp / tmp.sum(1, keepdim=True), pi)
            if role in ("output", "update", "n", "h"):
                val = (
                    outs[:, 1]
                    if role == "n"
                    else outs[:, 2]
                    if role == "h"
                    else (outs[:, :3] * pi[:, :, None]).sum(1)
                )
            else:
                assert previous is not None
                tmp, _ = advance476(previous, reset, coef, sign, obs, dense)
                cur = choose476(active, tmp, cur)
                val = read476(cur[0], mask, tab, dense)
                if role == "late":
                    val = torch.where(
                        (t == event + 2)[:, None],
                        (outs[:, :3] * pi[:, :, None]).sum(1),
                        val,
                    )
            ans = torch.where(active[:, None], val, ans)
        out.append(ans)
        # Reads are final before any replacement of the carried state.
        write = (active & (t == event + 2)) if role == "late" else hit
        if role not in ("output", "update", "n", "h") and write.any():
            cur = choose476(write, blend(branches[:3], pi, reset, dense), cur)
        if role == "cut":
            cur = choose476(active & (t == event + 2), branches[0], cur)
        previous = cur
        if record:
            assert cur[0].min() >= -1.0e-12 and cur[0].max() <= 1 + 1.0e-12
            close(cur[0].flatten(1).sum(1), torch.ones_like(e))
            note = torch.cat(
                (
                    flat476(cur, dense),
                    e[:, None],
                    event[:, None],
                    z,
                    pi,
                    torch.where(hit[:, None], f, 0.0),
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


def train476(
    batch,
    coef,
    features=features_a476,
    roles=("live", "output"),
    four=False,
    policy=policy476,
    blend=blend476,
):
    data, records, y, at = batch
    bank = bank476(data, coef, prior469(records, coef), at, four=four)
    event = bank[1][-1][4]
    mask = (event[:, None] >= 0) & (torch.arange(20)[None, :] >= event[:, None] + 2)
    n = mask.sum(1)
    fitted, diary = {}, {}
    for role in roles:

        def objective(w, mode=role):
            p = path476(bank, coef, w, features, mode, policy=policy, blend=blend)[0]
            return ((cost(p, y) * mask).sum(1) / n.clamp_min(1)).sum() / (
                n > 0
            ).sum().clamp_min(1)

        fitted[role], diary[role] = fit(init(60), objective)
    return fitted, diary, event.tolist()


def fit_a476(batch, coef):
    return prev.fit_c475(batch, coef), *train476(batch, coef)


def experiment476(
    data,
    public,
    calls,
    coef,
    pred,
    errors,
    info,
    previous,
    trained,
    key,
    suffix,
    features=features_a476,
    four=False,
    extra=None,
    policy=policy476,
    blend=blend476,
):
    fitted, diary, training_events = trained
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        bank = bank476(data, coef, origin, at, four=four)

        def run(role="live", weights=w, source=bank, **kwargs):
            return path476(
                source,
                coef,
                weights,
                features,
                role,
                policy=policy,
                blend=blend,
                **kwargs,
            )

        path, tags, log = run(record=True)
        ref, _, dense = run(
            source=bank476(data, coef, origin, at, dense=True, four=four),
            dense=True,
            record=True,
        )
        errors.extend((close(path, ref), close(log, dense)))
        event = bank[1][-1][4]
        if controls:
            info["method"] = key
            for k, v in {
                "log": log.tolist(),
                "tags": tags,
                "weights": {k: v.tolist() for k, v in fitted.items()},
                "training": diary,
                "train_events": training_events,
                "events": event.tolist(),
            }.items():
                info[key + "_" + k] = v
            pred["switch"] = path
            pred["switch_check"] = ref
            base = torch.stack([s[-1][:, 0] for s in bank[1]], 1)
            skip = torch.stack([s[-1][:, 1] for s in bank[1]], 1)
            errors.extend(
                (close(base, pred["conditional473"]), close(skip, pred["skip_a475"]))
            )
            tm = torch.arange(20)[None] - event[:, None]
            active = (event[:, None] >= 0) & (tm >= 2)
            errors.append(close(path[~active], base[~active]))
            for role in (
                "n",
                "h",
                "uniform",
                "nov",
                "non",
                "noh",
                "reverse",
                "cut",
                "late",
                "output",
                "update",
                "refit",
            ):
                ans = (
                    run("output", fitted["output"])[0]
                    if role == "refit"
                    else run(role)[0]
                )
                pred[role + "_" + suffix] = ans
                errors.append(close(ans[~active], base[~active]))
                if role == "cut":
                    errors.append(
                        close(
                            ans,
                            torch.where(
                                (tm == 2)[:, :, None] & (event[:, None, None] >= 0),
                                path,
                                base,
                            ),
                        )
                    )
                if role == "n":
                    errors.append(
                        close(ans, torch.where(active[:, :, None], skip, base))
                    )
                if role == "late":
                    output = run("output")[0]
                    early = active & (tm == 2)
                    errors.append(
                        close(ans, torch.where(early[:, :, None], output, ans))
                    )
            if extra is not None:
                extra(run, bank, active)
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                short = run(
                    source=bank476(
                        step.a.prefix471(data, ids, size),
                        coef,
                        origin,
                        known,
                        size,
                        four=four,
                    ),
                    record=True,
                )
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
        info[key + "_restored"] = fixed[1]
        info[key + "_corrected"] = fixed[3].tolist()
        return fixed[0]

    return info, repair


def research_a476(data, core, public, calls, coef, pred, errors, trained):
    earlier, *more = trained
    info, previous = prev.research_c475(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["local475"] = pred.pop("switch")
    pred["local_check475"] = pred.pop("switch_check")
    return experiment476(
        data, public, calls, coef, pred, errors, info, previous, more, "fork", "a476"
    )


def study(seeds):
    return run_study475(seeds, research_a476, fit_a476)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

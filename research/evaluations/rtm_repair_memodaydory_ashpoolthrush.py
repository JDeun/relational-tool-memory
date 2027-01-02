"""Signed internal state revision from two omission contrasts after a conflict."""

import json

import rtm_repair_memodaydory_maplegrovebunting as prev
import torch
from rtm_repair_memodaydory_plumstonecurlew import (
    advance476,
    bank476,
    choose476,
    close,
    cost,
    features_a476,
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

SEEDS = range(448501001, 448501009)


def signal476(x, y):
    den = x + y
    return (x - y) / torch.where(den > 0, den, 1.0)


def gain476(x, n, h, strength):
    s, t = strength.unbind(1)
    shape = [len(s)] + [1] * (x.ndim - 1)
    return (s.view(shape) * signal476(x, n) + t.view(shape) * signal476(x, h)).exp()


def scale476(x):
    shape = [len(x)] + [1] * (x.ndim - 1)
    return x / x.flatten(1).sum(1).view(shape)


def signed476(f, w, role):
    hidden = (f @ w[:30].view(3, 10) + w[30:40]).tanh()
    weights = 3 * (hidden @ w[40:].view(10, 2)).tanh()
    if role == "reverse":
        return -weights
    if role == "swap":
        return weights.flip(1)
    if role == "noverify":
        return weights * weights.new_tensor([0.0, 1.0])
    if role == "noobs":
        return weights * weights.new_tensor([1.0, 0.0])
    return weights


def path_c476(bank, coef, w, role="live", dense=False, record=False):
    reset, seq = bank
    strength = reset.new_zeros(len(reset), 2)
    gain = reset.new_ones(len(reset), 2, 10, 2)
    tags, notes, out = [], [], []
    previous = None
    for t, (sign, mask, tab, obs, event, e, onset, branches, z, outs) in enumerate(seq):
        hit = (event >= 0) & (t == event + 1)
        active = (event >= 0) & (t >= event + 2)
        f = features_a476(onset, z, branches, role)
        strength = torch.where(hit[:, None], signed476(f, w, role), strength)
        v, n, h = branches
        g = gain476(v[0], n[0], h[0], strength)
        gain = torch.where(hit[:, None, None, None], g, gain)
        cur = v
        ans = outs[:, 0]
        if active.any():
            if role == "held":
                val = read476(scale476(v[0] * gain), mask, tab, dense)
            elif role == "raw":
                changes = gain476(outs[:, 0], outs[:, 1], outs[:, 2], strength)
                val = scale476(outs[:, 0] * changes)
            elif role == "n":
                val = outs[:, 1]
            elif role == "h":
                val = outs[:, 2]
            else:
                assert previous is not None
                tmp, _ = advance476(previous, reset, coef, sign, obs, dense)
                cur = choose476(active, tmp, cur)
                val = read476(cur[0], mask, tab, dense)
            ans = torch.where(active[:, None], val, ans)
        out.append(ans)
        if hit.any() and role not in ("held", "raw", "n", "h"):
            if dense:
                # Adjust each of the 28 phases then restore V's phase conditionals.
                whole = step.uplift(v[0], v[1]) * gain[:, :, step.LABEL]
                new = project(scale476(whole))
            else:
                new = scale476(v[0] * gain)
            cur = choose476(hit, (new, *v[1:]), cur)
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
                    torch.where(hit[:, None], f, 0.0),
                    gain.flatten(1),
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


def fit_c476(batch, coef):
    data, records, y, at = batch
    bank = bank476(data, coef, prior469(records, coef), at)
    event = bank[1][-1][4]
    mask = (event[:, None] >= 0) & (torch.arange(20)[None, :] >= event[:, None] + 2)
    n = mask.sum(1)
    fitted, diary = {}, {}
    for role in ("live", "held", "raw", "noverify", "noobs"):

        def objective(w, mode=role):
            p = path_c476(bank, coef, w, mode)[0]
            return ((cost(p, y) * mask).sum(1) / n.clamp_min(1)).sum() / (
                n > 0
            ).sum().clamp_min(1)

        fitted[role], diary[role] = fit(init(60), objective)
    return prev.fit_b476(batch, coef), fitted, diary, event.tolist()


def research_c476(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary, training_events = trained
    info, previous = prev.research_b476(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["quad476"] = pred.pop("switch")
    pred["quad_check476"] = pred.pop("switch_check")
    w = fitted["live"]
    at = torch.tensor([v[0] for v in calls])
    ids = torch.arange(len(calls))

    def build(records, controls):
        origin = prior469(records, coef)
        bank = bank476(data, coef, origin, at)
        path, tags, log = path_c476(bank, coef, w, record=True)
        full = bank476(data, coef, origin, at, dense=True)
        ref, _, dense = path_c476(full, coef, w, dense=True, record=True)
        errors.extend((close(path, ref), close(log, dense)))
        event = bank[1][-1][4]
        if controls:
            info.update(
                method="signed",
                signed_log=log.tolist(),
                signed_tags=tags,
                signed_weights={k: v.tolist() for k, v in fitted.items()},
                signed_training=diary,
                signed_train_events=training_events,
                signed_events=event.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            assert event.tolist() == info["fork_events"] == info["quad_events"]
            base = pred["conditional473"]
            tm = torch.arange(20)[None] - event[:, None]
            active = (event[:, None] >= 0) & (tm >= 2)
            errors.append(close(path[~active], base[~active]))
            for role in (
                "n",
                "h",
                "swap",
                "noverify",
                "noobs",
                "reverse",
                "cut",
                "held",
                "raw",
            ):
                ans = path_c476(bank, coef, w, role)[0]
                pred[role + "_c476"] = ans
                errors.append(close(ans[~active], base[~active]))
                if role == "cut":
                    errors.append(
                        close(
                            ans,
                            torch.where((active & (tm == 2))[:, :, None], path, base),
                        )
                    )
                if role in ("n", "h"):
                    errors.append(close(ans, pred[role + "_a476"]))
                if role in ("noverify", "noobs", "held", "raw"):
                    alt = path_c476(bank, coef, fitted[role], role)[0]
                    pred["fit" + role + "_c476"] = alt
                    errors.append(close(alt[~active], base[~active]))
            for size in range(1, 21):
                known = torch.where(at < size, at, -1)
                data_short = step.a.prefix471(data, ids, size)
                short = path_c476(
                    bank476(data_short, coef, origin, known, size), coef, w, record=True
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
        info["signed_restored"] = fixed[1]
        info["signed_corrected"] = fixed[3].tolist()
        assert (
            info["signed_corrected"] == info["quad_corrected"] == info["fork_corrected"]
        )
        return fixed[0]

    return info, repair


def study(seeds):
    return run_study475(seeds, research_c476, fit_c476)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

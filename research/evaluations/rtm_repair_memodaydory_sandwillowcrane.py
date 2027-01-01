"""Keep a two-group memory for the record with most initial influence."""

import json

import rtm_repair_memodaydory_silvermapleauk as a
import torch
from rtm_repair_memodaydory_silvermapleauk import (
    calibrate474,
    close,
    features474,
    output474,
    path474,
    prev,
    prior469,
    project,
    rank,
    step,
)

SEEDS = range(444301001, 444301009)
PATTERN = [[0] * 4, [1] * 4] + torch.eye(4, dtype=torch.long).tolist()
ROLES = ("zero", "reverse", "erase", "no_check")


def select474(origin, which=None):
    first, states = origin
    pattern = first.new_tensor(PATTERN)
    masses = states * first[:, :, None, None, None]
    visible = project(masses).flatten(2)
    group = pattern.T @ visible
    prior = first @ pattern
    delta = group - prior[:, :, None] * visible.sum(1, keepdim=True)
    score = delta.abs().sum(2)
    pick = (score >= score.max(1, keepdim=True).values - 1.0e-12).long().argmax(1)
    if which is not None:
        pick = torch.full_like(pick, which)
    flip = pattern.T[pick]
    keys = torch.stack((1 - flip, flip), 1)
    totals = (keys @ masses.flatten(2)).reshape(len(first), 2, 2, 28, 2)
    weights = (keys @ first[:, :, None]).squeeze(-1)
    assert weights.min() > 0
    severity = first.new_tensor([0.0, 1.0]).expand_as(weights)
    return (
        (weights, totals / weights[:, :, None, None, None]),
        severity,
        keys,
        pick,
        score,
    )


def signed474(f, w, ungated=False):
    scores = calibrate474(f, w)
    a = (scores[:, 1] - scores[:, 0]) / 2
    if not ungated:
        a = a * ((f[:, 1, 4] - f[:, 0, 4]) / 2).tanh()
    return torch.stack((-a, a), 1)


def live474(f, w, t):
    return signed474(f, w)


def unlimited474(f, w, t):
    return signed474(f, w, True)


def broadcast474(keys, severity):
    def policy(f, w, t):
        x = keys @ f
        now = x[:, :, 0]
        compact = features474(now, x[:, :, 1], now - x[:, :, 3], x[:, :, 7], severity)
        d = signed474(compact, w)
        return (d[:, None] @ keys).squeeze(1)

    return policy


def fit_b474(batch, coef):
    data, records, y = batch
    compact, severity, *_ = select474(prior469(records, coef))
    fitted, diary = a.learn474(
        data, compact, y, coef, ("live",), severity=severity, policy=live474
    )
    extra, notes = a.learn474(
        data,
        compact,
        y,
        coef,
        ("unlimited", "start"),
        severity=severity,
        policy=unlimited474,
    )
    return a.fit_a474(batch, coef), {**fitted, **extra}, {**diary, **notes}


def research_b474(data, core, public, calls, coef, pred, errors, trained):
    earlier, fitted, diary = trained
    info, previous = a.research_a474(
        data, core, public, calls, coef, pred, errors, earlier
    )
    pred["past474"] = pred.pop("switch")
    pred["past_check474"] = pred.pop("switch_check")
    w = fitted["live"]
    ids = torch.arange(len(calls))

    def build(records, controls):
        full = prior469(records, coef)
        compact, severity, keys, pick, score = select474(full)

        def run(role="live", **kwargs):
            return path474(
                data,
                coef,
                compact,
                w,
                role,
                severity=severity,
                policy=live474,
                **kwargs,
            )

        path, tags, log, parts = run(record=True)
        ref, _, dense, all_parts = path474(
            data,
            coef,
            full,
            w,
            dense=True,
            record=True,
            policy=broadcast474(keys, severity),
        )
        errors.extend(
            (
                close(path, ref),
                close(log[:, :, 10:], dense[:, :, 30:]),
                close(parts, keys[:, None] @ all_parts),
            )
        )
        for i in (0, 1, 2, 4):
            group = dense[:, :, i * 6 : i * 6 + 6] @ keys.transpose(1, 2)
            errors.append(close(log[:, :, i * 2 : i * 2 + 2], group))
        errors.append(close(dense[:, :, 18:24], log[:, :, 6:8] @ keys))
        if controls:
            info.update(
                method="selected",
                single_log=log.tolist(),
                single_tags=tags,
                single_weights={key: v.tolist() for key, v in fitted.items()},
                single_training=diary,
                single_pick=pick.tolist(),
                single_score=score.tolist(),
            )
            pred["switch"] = path
            pred["switch_check"] = ref
            zero = run("zero", record=True)
            info["single_nominal"] = zero[2][:, :, :2].tolist()
            for role in ROLES:
                pred[role + "_b474"] = zero[0] if role == "zero" else run(role)[0]
            for k in ("start", "unlimited"):
                pred[k + "_b474"] = path474(
                    data,
                    coef,
                    compact,
                    fitted[k],
                    k,
                    severity=severity,
                    policy=unlimited474,
                )[0]
            pred["output_b474"] = output474(log, zero[3])
            for k in ("zero_b474", "erase_b474"):
                errors.append(close(pred[k], pred["conditional473"]))
            for j in range(4):
                q = select474(full, j)[0]
                fixed = path474(data, coef, q, w, severity=severity, policy=live474)[0]
                pred["record" + str(j) + "_b474"] = fixed
                if (pick == j).any():
                    errors.append(close(fixed[pick == j], path[pick == j]))
            for size in range(1, 21):
                short = path474(
                    step.a.prefix471(data, ids, size),
                    coef,
                    compact,
                    w,
                    size=size,
                    record=True,
                    severity=severity,
                    policy=live474,
                )
                assert (
                    short[1] == tags[:size]
                    and torch.equal(short[0], path[:, :size])
                    and torch.equal(short[2], log[:, :size])
                )
        return path, tags, log, pick

    path, tags, log, pick = build(public, True)

    def repair(records):
        rank(previous(records))
        clean = [step.a.flip(x[0], x[1]) for x in records]
        fixed, restored, notes, choices = build(clean, False)
        for src, original, expected, values, sel in (
            (public, path, tags, log, pick),
            (clean, fixed, restored, notes, choices),
        ):
            replay, got, entries, id2 = build(src, False)
            assert (
                expected == got
                and torch.equal(original, replay)
                and torch.equal(values, entries)
                and torch.equal(sel, id2)
            )
        info["single_restored"] = restored
        info["single_corrected"] = choices.tolist()
        return fixed

    return info, repair


def study(seeds):
    return prev.run_study473(seeds, research_b474, fit_b474)


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))

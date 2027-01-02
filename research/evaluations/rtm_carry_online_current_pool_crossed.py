"""R2624–2627. Cross fixed and updated surprise at training and at inference."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_pool_posterior_score as prev
import torch

fit = prev.fit
run = prev.run
train = prev.train
score = prev.score
study = prev.gate.cf.study
FIXED = prev.hull.prev.REF
REF = "272e5101679f93edfac66021102a3f952303ed62c777c76ddee6c13272a23775"
KINDS = ("internal", "direct")


def material(replay, lock):
    refs = []
    for n, sha in (("2600-replies", FIXED), ("2623-posterior", REF)):
        path = train.PATH.with_name(f"rtm-autoresearch-{n}.json")
        assert prev.stable.model.sha(path) == sha
        refs.append(json.loads(path.read_text()))
    assert lock == REF
    fixed, reads = fit.reply.load(refs[0]["train"])
    updated, posterior = fit.load(refs[1]["train"])
    assert (
        posterior == refs[1]["posterior"] and reads == refs[0]["reads"] == fit.READ_LOCK
    )
    a, _ = fit.reply.vectors(reads, True)
    b, _ = fit.vectors(posterior, True)
    raw, _, _, _ = prev.joint.verify(prev.gate.cf.SOURCE)
    coef, _ = fit.base.load(prev.direction.LOCK)
    ctx = prev.joint.old.score.test.prepare(replay)
    return ctx, refs, (raw, coef, (fixed, updated), a, b)


def cases(replay, ctx, stop, data):
    raw, coef, heads, old, new = data
    x, _, active, b, f = run.prev.inputs(replay, ctx, stop)
    idx = (*np.indices(stop.shape), stop)
    features = run.prev.fit.features(x, f - b, True)
    direct = np.tanh(raw["direct"][idx])
    common = np.clip(1 + run.fold(features, direct, coef), 0, 1)
    delta = abs(new["surprise"][idx][..., 0]) - abs(old["surprise"][idx][..., 0, None])
    change = np.where(active, delta, 0.0)
    values = {}
    for k in KINDS:
        z = new[k][idx]
        fixed = np.broadcast_to(old[k][idx][..., None, :], z.shape)
        outputs = []
        for group in heads:
            w = group[k]
            offset = common + run.fold(features, direct, w["folded"])
            for t in (fixed, z):
                alpha = np.clip(offset + prev.fold(features, t, w["theta"]), 0.0, 1.0)
                outputs.append(b + (f - b) * np.where(active, alpha, 0.0))
        values[k] = np.stack(outputs)
        np.testing.assert_array_equal(
            values[k][:, ~active], np.broadcast_to(b[~active], (4, (~active).sum()))
        )
    number, err = score.trial.prefix.audit(
        np.stack([change, *values["internal"], *values["direct"]], -1), ctx[1], ctx[2]
    )
    assert number > 0 and err < 1e-10
    return values, change, {"prefixes": number, "maxError": err}


def split(loss, change):
    l00, l01, l10, l11 = loss
    a = ((l00 - l01) + (l10 - l11)) / 2
    b = ((l00 - l10) + (l01 - l11)) / 2
    np.testing.assert_allclose(a + b, l00 - l11, rtol=0, atol=1e-14)
    inc = a * (change > 1e-12)
    dec = a * (change < -1e-12)
    rest = a * (abs(change) <= 1e-12)
    np.testing.assert_array_equal(inc + dec + rest, a)
    return {
        "inference": a,
        "training": b,
        "increase": inc,
        "decrease": dec,
        "other": rest,
    }


def intervals(rows, draws):
    mu = np.array([r["mean"] for r in rows.values()])
    boot = np.column_stack(draws)
    assert boot.shape[1] == len(mu) and np.isfinite(boot).all()
    std = boot.std(0, ddof=1)
    live = (std > 0) & (np.ptp(boot, axis=0) > 0)
    c = None
    if live.any():
        t = np.abs((boot[:, live] - mu[live]) / std[live]).max(axis=1)
        c = float(np.quantile(t, 0.95))
    for j, r in enumerate(rows.values()):
        r["bounds"] = (
            [float(mu[j] + s * c * std[j]) for s in (-1, 1)] if live[j] else None
        )
    return c


def average_paths(v):
    return np.einsum("hpt,p->ht", v, train.W).reshape(3, 128, 64)


def report(replay, lock):
    ctx, refs, data = material(replay, lock)
    early = ctx[4]["internal"]
    all_q = {
        name: cases(replay, ctx, stop, data)
        for name, stop in (("alarm", early), ("fourth", np.full_like(early, 3)))
    }
    y = score.trial.review.previous.score.prior.prev.source.direct.load()[3].reshape(
        384, 1, 64
    )
    rows = {}
    draws = []
    summaries = {}
    for name, (values, change, audit) in all_q.items():
        summary = {"audit": audit}
        for k, q in values.items():
            risk, masks = score.trial.review.previous.risks(q)
            loss = (q - y) ** 2
            np.testing.assert_allclose(
                risk, np.stack([average_paths(v) for v in loss]), rtol=0, atol=1e-13
            )
            for ref, i in zip(refs, (0, 3), strict=True):
                np.testing.assert_allclose(
                    risk[i].mean(),
                    ref["profiles"][name]["brier"][k],
                    rtol=0,
                    atol=1e-13,
                )
                for phase in score.TARGET:
                    expected = 0.0
                    if i == 3:
                        expected = -ref["rows"][name + "/fixed/" + phase]["mean"]
                        if k == "direct":
                            tag = name + "/direct/" + phase
                            expected += (
                                ref["rows"][tag]["mean"] - refs[0]["rows"][tag]["mean"]
                            )
                    np.testing.assert_allclose(
                        (risk[i] - risk[0])[masks[phase]].mean(),
                        expected,
                        atol=1e-13,
                        rtol=0,
                    )
            parts = {tag: average_paths(v) for tag, v in split(loss, change).items()}
            summary[k] = {}
            for phase in score.TARGET:
                mask = masks[phase]
                losses = risk[:, mask].mean(1)
                summary[k][phase] = {
                    "loss": losses.tolist(),
                    "other": float(parts["other"][mask].mean()),
                }
                for tag, v in parts.items():
                    if tag == "other":
                        continue
                    r, boot = study.contrast(v, mask, ctx[-1])
                    rows[f"{name}/{k}/{phase}/{tag}"] = r
                    draws.append(boot)
        summaries[name] = summary
    assert len(rows) == 32 and len(ctx[-1]) == 20000
    critical = intervals(rows, draws)
    return {
        "run": 2627,
        "fixed": FIXED,
        "updated": lock,
        "order": ["00", "01", "10", "11"],
        "profiles": summaries,
        "critical": critical,
        "rows": rows,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(score.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))

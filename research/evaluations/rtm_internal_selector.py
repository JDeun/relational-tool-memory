"""R783. Use the frozen model to choose a new observation, holding previous actions fixed."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_probe as probe
import rtm_delayed_confirmation as delayed
import rtm_experience_gate as gate
import torch

from rtm_model.revision_evidence import digest

b, profile, ROOT = probe.b, probe.profile, probe.ROOT


def distributions(table):
    likelihood = 0.01 + 0.98 * ((torch.arange(16)[:, None] >> torch.arange(1, 4)) & 1).double()
    joint = torch.einsum("cm,mkr->kcrm", table, torch.stack([1 - likelihood, likelihood], 2))
    sym = joint.reshape(3, 3, 2, 8, 2).sum(3)
    assert float((sym.sum((1, 2, 3)) - 1).abs().max()) < 1e-10
    return sym


def tasks():
    arc = probe.read()
    extra = b.fresh.read(ROOT / "rtm-autoresearch-782-extra.json.gz")
    result = []
    for args, replies, ref, labels in probe.panels(arc, extra):
        first, prior, rows, slots, surveys, _ = args
        m = profile.noise.causes.Filter(torch.lerp(prior, first, 0.5), prior)
        for i, (obs, base, point, _) in enumerate(rows):
            if i in slots:
                stable = (m.fixed + m.waiting) @ obs
                changed = m.active[0].sum((0, 1)) @ obs
            mass = m.observe(obs, base)
            selected = point
            reply = None
            if i in slots:
                table = torch.stack([stable, changed, m.fault])
                table /= table.sum()
                cells = distributions(table)
                utility, cause = probe.gains(table)
                ctx = 2 * surveys[i][1] + surveys[i][2] % 2
                candidates = [n for n in range(4) if n != surveys[i][2]]
                selected = candidates.index(ref[i]["choices"]["value"]) + 1
                answers = [replies[i, n] for n in candidates]
                reply = answers[selected - 1]
                observed = cells[torch.arange(3), :, torch.tensor(answers), :].sum(1)
                forecasts = observed[:, 1] / observed.sum(1)
                before = float(mass[1::2].sum())
                assert abs(float(forecasts[selected - 1]) - ref[i]["direct"]["value"]) < 1e-10
                result.append(
                    {
                        "ctx": ctx,
                        "masses": cells.reshape(3, 12).tolist(),
                        "value": utility.tolist(),
                        "cause": cause.tolist(),
                        "prior": before,
                        "first": point - 1,
                        "choice": selected - 1,
                        "novel": ref[i]["novel"],
                        "forecasts": forecasts.tolist(),
                        "label": int(labels[i]),
                    }
                )
            posterior = profile.finish(m, obs, selected, reply)
            assert abs(float(posterior[1::2].sum()) - ref[i]["direct"]["value"]) < 1e-10
    assert len(result) == 256
    return result


def encode(samples):
    return [[s["ctx"], v + [0.0] * 4, 0.5] for s in samples for v in s["masses"]]


def select(values, first):
    return np.array([max(range(3), key=lambda p: (v[p], p == i, -p)) for v, i in zip(values, first, strict=True)])


def centered(v):
    return v - v.mean(1, keepdims=True)


def train(x, ctx, utility, actual, *, skip=-1):
    assert x.shape[:2] == (256, 3)
    groups = np.arange(256) // 8 % 8
    residual = centered(actual - utility)
    out = utility.copy()
    off = utility.copy()
    for g in range(8):
        fold = groups == g
        fit = ~fold & (groups != skip)
        z = np.zeros_like(x)
        for k in range(4):
            mask = ctx == k
            observed = x[mask & fit].reshape(-1, x.shape[-1])
            assert len(observed) > 0
            std = observed.std(0)
            std[std < 1e-10] = 1.0
            z[mask] = (x[mask] - observed.mean(0)) / std
        z = centered(z)
        a = z[fit].reshape(-1, x.shape[-1])
        w = np.linalg.solve(a.T @ a + 100 * np.eye(x.shape[-1]), a.T @ residual[fit].reshape(-1))
        out[fold] += z[fold] @ w
        off[fold] += centered(np.zeros_like(z[fold])) @ w
    return out, off


def audit(samples, rows, files):
    expected = encode(samples)
    assert [(r[0], r[2]) for r in rows] == [(r[0], r[2]) for r in expected]
    np.testing.assert_allclose([r[1] for r in rows], [r[1] for r in expected], rtol=0, atol=1e-10)
    raw = np.array([v[1][:12] for v in rows])
    features = {"linear": raw, "quadratic": gate.quadratic(raw)}
    ctx = np.array([s["ctx"] for s in samples])
    models = {}
    for f in files:
        p = b.fresh.read(f)
        name = p["model"]
        assert name in gate.regime.MODELS and name not in models and p["input"] == digest(rows)
        ref = b.fresh.read(ROOT / f"rtm-autoresearch-751-{name}.json.gz")
        assert p["bridge"] == b.fresh.BRIDGES[674][name][1]
        assert all(p[k] == ref[k] for k in ("calibration", "geometry", "public", "report"))
        ordinary = p["ordinary"].values()
        clean = sum(v["cases"] for v in ordinary) == 612 and all(v["maxLogitDelta"] == 0 for v in ordinary)
        features[name] = np.asarray(p["aligned"]) - np.asarray(p["anchors"])[ctx.repeat(3), 16:]
        assert features[name].shape == (768, 16)
        models[name] = {"ordinaryPreserved": clean, "sha256": b.decoder.sha256_file(f)}
    columns = {k: np.array([s[k] for s in samples]) for k in samples[0]}
    y = columns["label"]
    value, cause = columns["value"], columns["cause"]
    loss = (columns["forecasts"] - y[:, None]) ** 2
    actual = (columns["prior"] - y)[:, None] ** 2 - loss
    first = columns["first"]
    choices = {
        "direct": select(value, first),
        "cause": select(value + 0.1 * cause, first),
        "same": first,
        "oracle": np.argmin(loss, axis=1),
    }
    np.testing.assert_array_equal(choices["direct"], columns["choice"])
    for name, x in features.items():
        on, off = train(x.reshape(256, 3, -1), ctx, value, actual)
        choices[name] = select(on, first)
        if name in models:
            # A common zero activation for all candidates cancels after within-query centering.
            choices[name + "/off"] = select(off, first)
            np.testing.assert_array_equal(choices[name + "/off"], choices["direct"])
    losses = {k: loss[np.arange(256), v] for k, v in choices.items()}
    for name, row in models.items():
        controls = ("direct", "cause", "linear", "quadratic", name + "/off")
        scores = {k: delayed.compare(losses[k] - losses[name], columns["novel"]) for k in controls}
        row.update(comparisons=scores, advance=row["ordinaryPreserved"] and all(v["pass"] for v in scores.values()))
    return {
        "run": 783,
        "newTargets": 0,
        "decisions": 256,
        "input": digest(rows),
        "models": models,
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "changesFromDirect": {k: int((v != choices["direct"]).sum()) for k, v in choices.items()},
        "choices": {k: v.tolist() for k, v in choices.items() if k != "oracle"},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "audit"])
    parser.add_argument("queries", type=Path)
    parser.add_argument("proofs", type=Path, nargs="*")
    args = parser.parse_args()
    torch.set_num_threads(1)
    samples = tasks()
    if args.mode == "prepare":
        b.fresh.write(args.queries, {"rows": encode(samples)})
    else:
        rows = b.fresh.read(args.queries)["rows"]
        assert len(args.proofs) == 2
        b.decoder.print_report(audit(samples, rows, args.proofs))


if __name__ == "__main__":
    main()

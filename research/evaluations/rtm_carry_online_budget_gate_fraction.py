"""R5171. Estimate a conservative fraction on validation and match correction energy."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_crosscheck as runtime
import torch

REG = "5f8b5998b6fe787cc27a586e5fbfc68c08c24a7d"
cross = runtime.cross
basis = cross.basis
NAMES = ("binary", "soft", "global", "matchBinary", "matchSoft")


def curve(data, z):
    b, c = data
    delta = z.clone()
    delta[:, 4] -= 1
    d = ((b - c[..., 4, :] - c[..., 4]) * delta).sum(-1)
    square = (delta * (c @ delta[..., None]).squeeze(-1)).sum(-1)
    assert float(square.min()) >= -1e-15
    v = square.clamp_min(0)
    gain, base = cross.support.difference(b, c, z)
    assert float((gain - d + v).abs().max()) < 1e-14
    return d, v, base.sum(1)


def conservative(d, v):
    ok = (v > 0) & (d > 1e-14)
    ratios = torch.where(ok, d / (2 * torch.where(ok, v, 1.0)), 0.0).clamp(0, 1)
    t = ratios.amin(0)
    assert (t * (d - v * t) >= -1e-14).all()
    return t


def match(v, t):
    den = v.sum()
    q = (
        torch.sqrt((v * t.square()).sum() / den).clamp(0, 1)
        if den > 0
        else t.new_zeros(())
    )
    assert abs(float((v * (q.square() - t.square())).sum())) < 1e-14
    return q.expand_as(t)


def derive(data, main, z, binary):
    moments = [curve(g, z) for g in data]
    d, v = [torch.stack([m[i][main].mean(0) for m in moments]) for i in range(2)]
    soft = conservative(d, v)
    uniform = conservative(d.sum(1), v.sum(1)).expand_as(soft)
    group, _ = cross.support.classify(data, main, z)
    assert torch.equal(group == 3, binary.bool())
    rules = {
        "binary": binary,
        "soft": soft,
        "global": uniform,
        "matchBinary": match(v, binary),
        "matchSoft": match(v, soft),
    }
    return rules, d, v


def raw_check(rows, z, rules):
    d, v, base = curve(cross.support.aggregate(rows), z)
    anchor = torch.zeros_like(z)
    anchor[:, 4] = 1
    errors = []
    scores = {}
    for name, t in rules.items():
        mix = anchor + t[:, None] * (z - anchor)
        actual = torch.stack(
            [4 * cross.witness.evaluate([r], mix.reshape(24, 9, 5)) for r in rows]
        )
        expected = base + ((d - v * t) * t).sum(1)
        errors.append(float((actual.mean(0) - expected).abs().max()))
        scores[name] = actual
    assert max(errors) < 1e-12
    return scores, max(errors)


def policy(index, mode, i, doc, original, expanded, main, bank):
    arm = cross.ARMS[index]
    source = "internal" if mode == "off" else mode
    entry = doc["results"][arm]["records"][source][i]
    train, valid, test = cross.split(*divmod(i, 2))
    assert (
        entry["train"] == train
        and entry["validation"] == valid
        and entry["test"] == test
    )
    logits, cuts = runtime.decode(doc, entry)
    z = logits.softmax(-1)[..., 1:].reshape(216, 5)
    binary = z.new_tensor(entry["groups"]["separate"]).eq(3).to(z)
    rec = {}
    if mode == "off":
        rules = bank[i]
        assert torch.equal(rules["binary"], binary)
    else:
        rows = [cross.rows(original, expanded, g, index, mode, cuts) for g in valid]
        rules, d, v = derive(
            [cross.support.aggregate(r) for r in rows], main, z, binary
        )
        rec["validationError"] = max(raw_check(r, z, rules)[1] for r in rows)
        rec["D"] = d.tolist()
        rec["V"] = v.tolist()
        if mode == "internal":
            bank[i] = rules
    held = cross.rows(original, expanded, test, index, mode, cuts)
    scores, error = raw_check(held, z, rules)
    old = doc["results"][arm]["records"][mode][i]["scores"]["separate"]
    binary_error = float((scores["binary"] - z.new_tensor(old)).abs().max())
    actual = torch.stack(
        [
            runtime.score(expanded[j], index, mode, logits, cuts, rules["soft"])
            for j in test
        ]
    )
    runtime_error = float((scores["soft"] - actual).abs().max())
    assert max(error, binary_error, runtime_error) < 1e-12
    rec.update(
        {
            "trust": {name: t.tolist() for name, t in rules.items()},
            "scores": {name: t.tolist() for name, t in scores.items()},
            "error": error,
            "binaryError": binary_error,
            "runtimeError": runtime_error,
        }
    )
    return rec


def summarize(records, old, mask, names=NAMES):
    raw = {name: {} for name in names}
    for mode, group in records.items():
        for name in names:
            x = np.array([record["scores"][name] for record in group])
            raw[name][mode] = x.reshape(3, 2, 4, 24).mean(1).reshape(12, 24)
    for name in names:
        for k in ("fixed", "odds"):
            raw[name][k] = (
                np.array(old["means"][k])
                .reshape(3, 1, 24)
                .repeat(4, axis=1)
                .reshape(12, 24)
            )
    out = {}
    for name in names:
        s = {**raw[name], **{k: raw[k]["internal"] for k in names if k != name}}
        out[name] = cross.fit.previous.summarize(s, mask)
    return out


@torch.no_grad()
def report(folder):
    p = basis.t.path("5170-gate-crossfit.json")
    assert basis.t.sha(p) == runtime.LOCK
    doc = json.loads(p.read_text())
    meta, panels, expanded = cross.load(folder)
    main = torch.tensor([k.endswith("/all") for k in meta["keys"]])
    results = {}
    for index, arm in enumerate(cross.ARMS):
        bank = {}
        records = {}
        for mode in cross.MODES:
            records[mode] = [
                policy(index, mode, i, doc, panels, expanded, main, bank)
                for i in range(6)
            ]
            print(arm, mode, file=sys.stderr, flush=True)
        old = doc["results"][arm]["separate"]
        stats = summarize(records, old, np.tile(main.numpy(), 3))
        for mode in cross.MODES:
            np.testing.assert_allclose(
                stats["binary"]["means"][mode], old["means"][mode], rtol=0, atol=1e-12
            )
        results[arm] = {"records": records, **stats}
    return {
        "run": 5171,
        "registration": REG,
        "source": runtime.LOCK,
        "keys": doc["keys"],
        "controls": cross.fit.previous.CONTROLS,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder), sort_keys=True, allow_nan=False))

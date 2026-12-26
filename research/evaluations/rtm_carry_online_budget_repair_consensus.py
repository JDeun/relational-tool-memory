"""R5297. Paired directional support for restoring the presented binding."""

import json

import numpy as np
import rtm_carry_online_budget_margin_frontier as prev
import torch

old = prev.old
REG = "67cc11f040b0c3cff641d113ad68c4030f9f86f8"
LOCK = "ce624e105ad12b9c0282d2b81f12e21ea2ca6e8b432817521d6d4e26805621b5"
PAIRS = ("II", "ID", "DI", "DD", "CI", "CD", "IC", "DC")
FIELDS = ("gain", "falseEdit", "recovered", "disagreement")


def model(side, kind):
    if kind == "C":
        return "conditional"
    return old.ctx.ARMS[side] + ("/internal" if kind == "I" else "/direct")


def agree(x, y):
    if x.shape != y.shape:
        raise ValueError("Mismatched votes")
    return np.where(x == y, x, 0)


def measure(choice, received, conflict):
    clean = received == 0
    false = clean & (choice != 0)
    good = ~clean & ((choice + received) % 3 == 0)
    gain = good.astype(float) - false
    summary = np.stack((gain, false, good, conflict), axis=-1).mean(2)
    return np.stack([summary[:, sl].mean((0, 1)) for sl in prev.prior.WINDOWS.values()])


def prepare():
    def load(tag, digest):
        p = old.ctx.ROOT / f"rtm-autoresearch-{tag}.json"
        assert old.transfer.pred.sha(p) == digest
        return json.loads(p.read_text())

    ref = load("5296-margin-frontier", LOCK)
    saf = load("5291-calibrated-safety", ref["source"])
    bayes = load("5288-delayed-posterior", saf["source"])
    rate = load("5281-proposal-rate", bayes["source"])
    orig = load("5279-binding-margin", rate["source"])
    x, signals, hashes, _ = old.ctx.train_rows()
    assert (
        hashes == orig["training"]
        and old.transfer.pred.sha(old.transfer.QWEN) == orig["reads"]
    )
    base = old.ctx.fit(x, signals, True)
    test, _ = prev.records(base, orig["thresholds"], False)
    rules = {}
    for m in next(iter(test.values()))[1]:
        name = str(m)
        a, b, _ = rate["calibration"][name]
        table = np.array(bayes["tables"][name])
        thresholds = np.array(
            [v if v is not None else np.inf for v in ref["thresholds"][name][0]]
        )
        rules[m] = (table, a, b, thresholds)
    return ref, test, rules


def predict(seen, params):
    table, a, b, cuts = params
    rate = prev.prior.bayes.rates(seen[..., :2], table, a, b)["joint"]
    gap, pick = (seen[..., k].reshape(old.TRIALS, 16, 16) for k in (2, 3))
    return prev.apply(cuts, rate, gap, pick).astype(np.int8)


def trial(sample, schedule, inputs, rules):
    idx, route, u, side = sample
    received = np.where(u < np.repeat(schedule, 128), side, 0)
    choices = {m: predict(v[idx, route, received], rules[m]) for m, v in inputs.items()}
    return choices, received.reshape(old.TRIALS, 16, 16)


def grade(choices, received):
    rows = {}
    for (name, j), choice in choices.items():
        rows.setdefault(name, []).append(
            measure(choice, received, np.zeros_like(choice))
        )
    for pair in PAIRS:
        for seed in range(5):
            x, y = (
                choices[model(i, c), 0 if c == "C" else seed]
                for i, c in enumerate(pair)
            )
            rows.setdefault(pair, []).append(measure(agree(x, y), received, x != y))
    return {k: np.mean(v, axis=0) for k, v in rows.items()}


def assess(pooled):
    decisions = {}
    for pair in ("II", "ID", "DI"):
        controls = {model(i, c) for i, c in enumerate(pair)} | {"DD"}
        for i, c in enumerate(pair):
            if c == "I":
                controls.update(pair[:i] + r + pair[i + 1 :] for r in "DC")
        wins = [
            name
            for name, row in pooled.items()
            if row[pair][0, 0] > max(0, *[row[k][0, 0] for k in controls]) + 1e-12
        ]
        safe = bool(pooled["fall"][pair][[1, 3], 0].min() >= -1e-12)
        decisions[pair] = {
            "controls": sorted(controls),
            "wins": wins,
            "safe": safe,
            "pass": safe and len(wins) == 4,
        }
    return decisions


@torch.no_grad()
def report():
    ref, test, rules = prepare()
    results = {}
    for key, (_, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        results[key] = {
            name: grade(*trial(sample, schedule, data, rules))
            for name, schedule in old.SCENARIOS.items()
        }
    names = list(next(iter(results.values()))["fall"])
    pooled = {
        s: {n: np.mean([r[s][n] for r in results.values()], axis=0) for n in names}
        for s in old.SCENARIOS
    }
    results["pooled"] = pooled
    err = max(
        float(abs(v[:, :3] - np.array(ref["results"][k][s][n])[:, [4, 7, 8]]).max())
        for k, group in results.items()
        for s, row in group.items()
        for n, v in row.items()
        if n not in PAIRS
    )
    assert err < 1e-12
    return {
        "run": 5297,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "metrics": FIELDS,
        "seeds": old.SEEDS,
        "draws": old.TRIALS,
        "windows": list(prev.prior.WINDOWS),
        "maxError": err,
        "decisions": assess(pooled),
        "results": {
            k: {s: {n: v.tolist() for n, v in row.items()} for s, row in group.items()}
            for k, group in results.items()
        },
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))

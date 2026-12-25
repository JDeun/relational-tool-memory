"""Cross five early writes with the same output-only controls on fresh toy inputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_tangent_cross_check as replay
import rtm_repair_memodaydory_tangent_cross_grade as metric
import rtm_repair_memodaydory_tangent_fit as fit
import rtm_repair_memodaydory_tangent_trial as trial
import torch
import torch.nn.functional as F

REG = "20d9033fbe56b203bb9fafe515b0e0ba11ca880e"
PRIOR = "6ced56fa242c5e4a07d5a1945c3f3c6210295a790e102ca1e466987e0147a494"
FOLDER = "rtm-dory2-tangent-920440ca6"
SEEDS = (981701, 981801)
RATES = (0.9, 0.9, 0.9, 0.9, 0.5, 0.1)
METHODS = ("none", "vote", "inflate", "fit", "fitInflate")
META = {
    "registration": REG,
    "prior": PRIOR,
    "pairs": fit.SIZE,
    "paths": list(trial.ARMS[:5]),
    "methods": list(METHODS),
    "seeds": list(SEEDS),
    "rates": list(RATES),
    "primary": [1, 4],
    "direct": [0, 3],
    "threshold": 0.25,
    "required": trial.REQUIRED,
    "checkPairs": fit.CHECKS,
    "scope": "toy suffix, new draws with frozen learned directions",
}


def prereq():
    raw = io.load(io.ROOT / FOLDER / "tangent.json", PRIOR)
    return [
        {
            k: torch.from_numpy(raw[k][i])
            for k in ("q", "coef", "heads", "relation", "vector")
        }
        for i in range(2)
    ]


def cross(base, h, a, moved, heads, coef):
    if (
        base.shape != (5, len(h), 2, 3)
        or a.shape != (len(h), 2)
        or not torch.equal(base[..., 0], base[:1, ..., 0].expand(5, -1, -1))
    ):
        raise ValueError("Expected aligned signals and signed gates")
    choices = []
    ending = []
    for raw in base:
        late = raw[..., 1:]
        fitted = late + (fit.direct_features(h, raw, moved, a, heads) * coef).sum(-1)

        def boost(x):
            return x + 0.4 * a[..., None].abs() * x.sign()

        post = torch.stack(
            (late, late + 0.4 * a[..., None], boost(late), fitted, boost(fitted))
        )
        if not torch.isfinite(post).all():
            raise ValueError("Invalid late scores")
        first = raw[..., 0]
        at42 = first.abs() >= 0.25
        at46 = post[..., 0].abs() >= 0.25
        score = torch.where(at42, first, torch.where(at46, post[..., 0], post[..., 1]))
        choices.append(score > 0)
        ending.append(torch.where(at42, 42, torch.where(at46, 46, 51)).to(torch.int8))
    return torch.stack(choices), torch.stack(ending)


@torch.no_grad()
def capture_case(params, seed, i, *, serial=False):
    rate = RATES[i]
    h = fit.sample(seed + i, fit.SIZE, rate, observed=False) @ params["q"]
    data = trial.forecast(h, params, serial=serial)
    base = data["signals"][:5]
    a, moved = data["a"], data["moved"]
    heads = params["heads"]
    projection = (F.normalize(moved - h, dim=-1).unsqueeze(-2) * heads[1:, :-1]).sum(-1)
    bits, exits = cross(base, h, a, moved, heads, params["coef"])
    # Unchanged predictions for the four paths already defined for the first arm.
    for j, k in enumerate((0, 5, 6, 7)):
        raw = data["signals"][k]
        at42, at46 = (raw[..., :2].abs() >= 0.25).unbind(dim=-1)
        check = torch.where(at42, 42, torch.where(at46, 46, 51))
        answer = (
            torch.where(at42, raw[..., 0], torch.where(at46, raw[..., 1], raw[..., 2]))
            > 0
        )
        if not torch.equal(bits[0, j], answer) or not torch.equal(exits[0, j], check):
            raise ArithmeticError("Baseline correction changed")
    obs, y = fit.sample(seed + i + 10, fit.CHECKS, rate)
    probe = trial.probe(obs @ params["q"], y, params)
    return {
        "base": base,
        "projection": projection,
        "a": a,
        "bits": bits,
        "exits": exits,
        "probe": probe,
    }


def capture(serial=False):
    params = prereq()
    records = []
    for j, seed in enumerate(SEEDS):
        records.append(
            trial.stack(
                [
                    capture_case(params[j], seed, i, serial=serial)
                    for i in range(len(RATES))
                ]
            )
        )
    return {k: x.numpy() for k, x in trial.stack(records).items()}


def verify(archive):
    serial = capture(serial=True)
    if archive.keys() != serial.keys():
        raise ValueError("Missing data")
    errors = {}
    for k, v in serial.items():
        raw = archive[k]
        if v.shape != raw.shape or v.dtype != raw.dtype or not np.isfinite(raw).all():
            raise ValueError("Unexpected trace")
        if v.dtype == np.float64:
            np.testing.assert_allclose(raw, v, rtol=1e-9, atol=1e-9)
            errors[k] = float(abs(raw - v).max())
        elif not np.array_equal(v, raw):
            raise ValueError("Serial decision or probe mismatch")
    return errors


def checked(bits, exits, probe):
    if probe.shape != (fit.CHECKS,) or probe.dtype != bool:
        raise ValueError("Invalid audit")
    if probe.sum() >= trial.REQUIRED:
        return bits, exits
    return tuple(np.broadcast_to(x[:1, :1], x.shape) for x in (bits, exits))


def verdict(bases):
    if len(bases) != 2 or any(len(x["cases"]) != len(RATES) for x in bases):
        raise ValueError("Expected two complete groups")
    results = []
    for block in bases:
        s = block["stable"]
        preserved = all(
            case["checkedHits"][1][4] >= case["hits"][0][0]
            for case in block["cases"][4:]
        )
        results.append(
            {
                "accuracy": s["winAll"],
                "work": s["lessWorkDirect"],
                "leaveOne": s["leaveOneOutDirect"],
                "recheck": preserved,
            }
        )
    return {"criteria": results, "passed": all(all(rule.values()) for rule in results)}


def score(path, seal):
    archive = io.load(path, seal)
    info = json.loads(path.read_text())
    if any(info.get(k) != v for k, v in META.items()):
        raise ValueError("Protocol mismatch")
    errors = verify(archive)
    params = prereq()
    results = []
    for j, seed in enumerate(SEEDS):
        stable = []
        cases = []
        for i, rate in enumerate(RATES):
            trace = {k: x[j, i] for k, x in archive.items()}
            bits, exits, probe = (trace[k] for k in ("bits", "exits", "probe"))
            a = trace["a"]
            if not replay.verify(
                trace["base"],
                a,
                trace["projection"],
                params[j]["coef"].numpy(),
                bits,
                exits,
            ):
                raise ArithmeticError("Failed scalar grade")
            _, y = fit.sample(seed + i, fit.SIZE, rate)
            truth = y.numpy() > 0
            allowed = a != 0
            score = metric.summarize(bits, exits, truth, allowed)
            b, e = checked(bits, exits, probe)
            after = metric.summarize(
                b,
                e,
                truth,
                allowed if probe.sum() >= trial.REQUIRED else np.zeros_like(allowed),
            )
            cases.append(
                {
                    **score,
                    "probe": int(probe.sum()),
                    "checkedHits": after["hits"],
                    "checkedWork": after["work"],
                }
            )
            if i < 4:
                stable.append((bits, exits, truth, allowed))
        full = [np.concatenate(col, axis=-2) for col in zip(*stable, strict=True)]
        joint = metric.summarize(*full)
        for k in (
            "hits",
            "both",
            "work",
            "fixed",
            "lost",
            "earlier",
            "later",
            "eligibleWrong46",
        ):
            if not np.array_equal(np.sum([x[k] for x in cases[:4]], axis=0), joint[k]):
                raise ArithmeticError("Panel totals diverged")
        results.append({"cases": cases, "stable": joint})
    return {
        "protocol": META,
        "seal": seal,
        "errors": errors,
        "bases": results,
        **verdict(results),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "collect" and not args.seal:
        if args.path.exists() or args.path.with_suffix(".npz").exists():
            raise FileExistsError(args.path)
        args.path.parent.mkdir(parents=True, exist_ok=True)
        io.save(args.path, META, capture())
    elif args.stage == "score" and args.seal:
        print(json.dumps(score(args.path, args.seal), sort_keys=True, allow_nan=False))
    else:
        parser.error("Seal required for scoring only")

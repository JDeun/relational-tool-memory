"""Replay erroneous, retracted and corrected confirmations on a fixed action log."""

from pathlib import Path
from statistics import fmean

import rtm_competing_causes as causes
import rtm_confirmation_trial as checker
import rtm_product_revision_prospective as trial
import torch

from rtm_model.revision_evidence import digest

b = causes.budget


def replay_fixed(inputs, ledger, model=causes.Filter):
    first, prior, rows = inputs
    state = model(first, prior)
    trace = []
    for i, (obs, base, point, witness) in enumerate(rows):
        state.observe(obs, base)
        memory, fault, changed = state.finish(point, witness, ledger.get(i))
        trace.append(torch.cat([memory, memory.new_tensor([fault, changed])]))
    result = torch.stack(trace)
    assert torch.isfinite(result).all()
    return result


def forecast(trace):
    return trace[:, :16][:, 1::2].sum(-1)


def streams(weights, archive, runs):
    sealed = archive["sealed"]
    assert digest(sealed) == archive["seal"]
    for index, run in enumerate(runs):
        trial.select_fixture(run)
        for j, scope in enumerate(sealed["data"]["groups"][str(run)]):
            start = index * 1024 + 64 * j
            cases = sealed["data"]["cases"][start : start + 64]
            source, inputs, _ = causes.primary(weights, scope)
            ledger = {i: checker.read(source, i, "confirm") for i, c in enumerate(cases) if c["selected"]["gain"]}
            assert len(ledger) == 8
            meta = scope["meta"]
            packets = archive["outcomes"][meta["name"]]
            labels = torch.tensor(
                [
                    trial.verified_outcome(meta, row, packet, archive["seal"], scope["split"])
                    for row, packet in zip(scope["rows"], packets, strict=True)
                ],
                dtype=torch.float64,
            )
            yield run, meta["name"], cases, inputs, ledger, labels


def check(name, cases, inputs, ledger, labels):
    original = replay_fixed(inputs, ledger)
    reference = torch.tensor(
        [row["memory"] + [row["channelProbability"], row["changeProbability"]] for row in cases], dtype=torch.float64
    )
    torch.testing.assert_close(original, reference, atol=1e-12, rtol=0)
    step = sorted(ledger)[2]
    working = dict(ledger)
    working[step] ^= 1
    baseline = forecast(original)
    report = {"scope": name, "index": step, "clean": float((baseline - labels).square().mean()), "flipFailed": False}
    try:
        contaminated = replay_fixed(inputs, working)
    except (FloatingPointError, AssertionError):
        report["flipFailed"] = True
    else:
        assert torch.equal(contaminated[:step], original[:step])
        prediction = forecast(contaminated)
        shift = (prediction - baseline).abs()
        report.update(
            {
                "flipped": float((prediction - labels).square().mean()),
                "peak": float(shift.max()),
                "stepsOverOnePoint": int((shift > 0.01).sum()),
                "lastShift": float(shift[-1]),
                "channelShift": float(contaminated[step, -2] - original[step, -2]),
            }
        )
    del working[step]
    removed = replay_fixed(inputs, working)
    assert torch.equal(removed[:step], original[:step])
    report["removed"] = float((forecast(removed) - labels).square().mean())
    working[step] = ledger[step]
    corrected = replay_fixed(inputs, working)
    report["restored"] = torch.equal(original, corrected)
    assert report["restored"]
    return report


def main():
    torch.set_num_threads(1)
    archive = b.fresh.read(Path("research/results/rtm-autoresearch-736-budget-evidence.json.gz"))
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = [check(*row[1:]) for row in streams(weights, archive, b.CONFIRM)]
    assert len(rows) == 32
    failures = sum(r["flipFailed"] for r in rows)
    summary = {
        "failures": failures,
        "restored": sum(r["restored"] for r in rows),
        "clean": fmean(r["clean"] for r in rows),
        "removed": fmean(r["removed"] for r in rows),
    }
    if not failures:
        summary.update(
            {
                "flipped": fmean(r["flipped"] for r in rows),
                "stepsOverOnePoint": sum(r["stepsOverOnePoint"] for r in rows),
                "peak": max(r["peak"] for r in rows),
                "scopesWithLastShiftOverOnePoint": sum(r["lastShift"] > 0.01 for r in rows),
            }
        )
    b.decoder.print_report({"run": 738, "cases": 2048, "seal": archive["seal"], "summary": summary, "scopes": rows})


if __name__ == "__main__":
    main()

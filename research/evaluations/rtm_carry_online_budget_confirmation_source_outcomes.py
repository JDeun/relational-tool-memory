"""R5619. Verify the remote-sealed forecasts locally before any target call."""

import argparse
import json

import numpy as np
import rtm_carry_online_budget_confirmation_source_predictions as prediction
import rtm_carry_online_budget_confirmation_source_stats as stats

evidence = prediction.evidence
tool = evidence.tool
SEAL = "a6a15a66adb59d08a99c6fe739a34d36579ec74a"
LOCK = "d604af75e487d7c98bb38094caee24055f4da2d26cbc79008ccee8b873645852"
DEST = evidence.ROOT / "rtm-autoresearch-5619-confirmation-source-outcomes.json"
RAW = DEST.with_suffix(".jsonl.gz")


def sealed():
    if evidence.sha(prediction.DEST) != LOCK:
        raise ValueError("Unrecognized forecast manifest")
    data = json.loads(prediction.DEST.read_text())
    if (
        evidence.sha(prediction.RAW) != data["raw"]
        or evidence.sha(evidence.DEST) != data["evidence"]
        or prediction.freeze() != LOCK
    ):
        raise ValueError("Forecast seal mismatch")
    with np.load(prediction.RAW) as f:
        predictions = {
            m: {arm: f[m + "_" + arm] for arm in stats.ARMS} for m in stats.MODELS
        }
        rows = f["features"]
    if len(rows) != tool.EPISODES or len(rows) != stats.N:
        raise ValueError("Incomplete trial")
    for i, row in enumerate(rows):
        kind, role, d, n = tool.design(i)
        if (
            tool.TOOLS[kind],
            role,
            str(0.25 * d) if d else "0",
            str(n),
        ) != stats.STRATA[i % 32] or [d, n] != row[:2].tolist():
            raise ValueError("Strata do not match the registered episode order")
    return predictions, rows


def audit(rows, targets, truth):
    if len(rows) != len(targets) or len(truth) != len(rows):
        raise ValueError("Incomplete audit")
    flags, switches = np.asarray(truth, dtype=int).T
    y = (rows[:, 3] == np.asarray(targets)).astype(int)
    return y, {
        "verified": len(y),
        "same": int(y.sum()),
        "inversions": int(flags.sum()),
        "switches": int(switches.sum()),
        "both": int((flags & switches).sum()),
        "activeCorrect": int((rows[:, 6] == flags).sum()),
        "passiveCorrect": int((rows[:, 7] == flags).sum()),
        "restored": len(rows),
        "byFault": {
            f"{flag}/{switch}": int(((flags == flag) & (switches == switch)).sum())
            for flag in (0, 1)
            for switch in (0, 1)
        },
    }


def score(forecasts, rows, fetch):
    targets = []

    def actual(i):
        n = tool.design(i)[-1]
        row = fetch(i, n, 0, "outcome")
        targets.append(row["values"]["parser"])
        return row

    digest = evidence.archive(RAW, actual, len(rows))
    truth = [tool.hidden(i) for i in range(len(rows))]
    y, observable = audit(rows, targets, truth)
    analysis = stats.analyze(forecasts, y)
    valid = all(
        observable[k] == len(y) for k in ("activeCorrect", "passiveCorrect", "restored")
    )
    doc = {
        "run": 5619,
        "registration": evidence.REG,
        "seal": SEAL,
        "predictions": LOCK,
        "raw": digest,
        "audit": observable,
        "analysis": analysis,
        "pass": analysis["pass"] and valid,
    }
    return evidence.save(DEST, evidence.line(doc))


def replay(i, n, p, phase):
    return tool.replay(i, n, p, phase, outcomes=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    args = parser.parse_args()
    values = sealed()
    if args.collect:
        with tool.tools(outcomes=True) as fetch:
            print(score(*values, fetch))
    else:
        if not RAW.exists() or not DEST.exists():
            raise FileNotFoundError("Signed outcomes required before verification")
        print(score(*values, replay))

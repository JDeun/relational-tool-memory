"""R1157. Score frozen one-record audits for actual value swaps."""

import numpy as np
import rtm_age_history_swap as test
import torch

LOCK = "443bbbe02e3fff8bf903c18b1e16ab0abba00b0ef1465bdcc5b412fbd7b871eb"


def summarize(rows):
    assert len(rows) == 64
    rates = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    np.testing.assert_allclose(rates["sign"].mean(1), 0.125, atol=1e-12, rtol=0)
    out = {k: float(v.mean()) for k, v in rates.items() if k != "equal"}
    kept = out["bit"] >= 0.175 and out["bit"] > out["rotated"]
    return {
        "hit": out,
        "trials": rates["equal"].size,
        "equal": int(rates["equal"].sum()),
        "linked": kept,
        "pass": kept and out["bit"] > out["table"],
        "byBlock": {k: v.mean(1).tolist() for k, v in rates.items()},
    }


def report():
    doc = test.test.b.fresh.read(test.PATH)
    assert test.test.digest(doc) == LOCK and doc == test.prepare()
    source = test.test.b.fresh.read(test.audit.study.archive(None))
    assert test.test.digest(source) == doc["source"]
    data = {"pairs": [], "mixed": []}
    bf = np.asarray(source["evidence"])
    for row, (plan, start, w, x, _, _) in zip(
        doc["rows"], test.audit.blocks(source), strict=True
    ):
        assert (row["seed"], row["start"]) == (plan["seed"], start)
        idx = np.asarray(plan["layouts"]["blocked"]["order"])[start : start + 16]
        assert np.all(idx // 64 == idx[0] // 64)
        panel = "pairs" if idx[0] < 64 else "mixed"
        actual = bf[np.asarray(plan["take"])[idx]]
        result = {"equal": abs(actual[test.I] - actual[test.J]) <= 1e-12}
        for name, values in row["choices"].items():
            p = np.array(values)
            np.testing.assert_allclose(p.sum(1), 1, rtol=0, atol=1e-12)
            result[name] = (p * test.MASK).sum(1)
        data[panel].append(result)
    tables = {k: summarize(v) for k, v in data.items()}
    return {
        "run": 1157,
        "choices": LOCK,
        "newTargets": 0,
        "scoredTargets": 0,
        "uniform": 0.125,
        "pass": all(v["pass"] for v in tables.values()),
        **tables,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    test.test.b.decoder.print_report(report())

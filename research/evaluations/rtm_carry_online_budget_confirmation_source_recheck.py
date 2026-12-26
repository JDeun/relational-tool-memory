"""R5631. Score chronological recurrent predictions and their recheck policies."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_confirmation_source_policy as policy

ROOT = Path(__file__).resolve().parents[1] / "results"
REG = "751c437547462f62d3b2b21f492f93b7aa65711e"
SOURCES = (
    "5628-confirmation-source-stream",
    "5629-confirmation-source-recurrent-qwen",
    "5630-confirmation-source-recurrent-gemma",
)
LOCKS = (
    "be30239790ad6457c548996ed40b2bd63dd660a9c9de38a64feb53fd3b11d9e3",
    "afebb157450ea95c3922e7503ac624cde22665b0ef9919bb3b6118e2cb21542a",
    "2463fb1c45790ca32dc5d5464ea1ea48b2cfa844d3b764cb571033916fa68d3d",
)
ARMS = ("hidden", "preMLP", "direct", "off", "cut", "reset", "fitted")
CONTROLS = ("off", "preMLP", "direct", "fitted")
MODELS = ("qwen", "gemma")
DEST = ROOT / "rtm-autoresearch-5631-confirmation-source-recheck.json"
RAW = DEST.with_suffix(".npz")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(i):
    p = ROOT / f"rtm-autoresearch-{SOURCES[i]}.json"
    if sha(p) != LOCKS[i]:
        raise ValueError("Unknown manifest")
    doc = json.loads(p.read_text())
    if (
        doc["registration"] != REG
        or doc["run"] != 5628 + i
        or sha(p.with_suffix(".npz")) != doc["raw"]
    ):
        raise ValueError("Changed forecasts")
    with np.load(p.with_suffix(".npz")) as f:
        values = {k: f[k] for k in f.files}
    if int(values["run"]) != 5628 + i or str(values["registration"]) != REG:
        raise ValueError("Changed input")
    return doc, values


def audit(doc, src, values):
    check = doc["live"]
    if (
        doc["source"] != src
        or check["ordinary"] != [6, 0]
        or len(doc["correction"]) != 3
    ):
        raise ValueError("Failed ordinary replay")
    for label, eps in [
        ("fullRaw", 1e-8),
        ("cacheRaw", 1e-8),
        ("offRaw", 1e-8),
        ("fullNormalized", 1e-7),
        ("cacheNormalized", 1e-7),
        ("offNormalized", 1e-7),
    ]:
        if not all(abs(x) <= eps for x in check[label].values()):
            raise ValueError(label)
    np.testing.assert_array_equal(values["names"], ARMS[:-1])
    for i, correction in enumerate(doc["correction"]):
        if max(correction["errors"].values()) > 1e-8 or correction["changed"] <= 1e-10:
            raise ValueError("Unverified recovery")
        base = f"audit_{i}_"
        np.testing.assert_array_equal(
            values[base + "ids"], np.linspace(0, 4912, 32).astype(int)
        )
        for name in ("", "States"):
            np.testing.assert_allclose(
                values[base + "restore" + name],
                values[base + "clean" + name],
                rtol=0,
                atol=1e-8,
            )
        actual = values[f"predictions_{i}"][0, values[base + "ids"]]
        np.testing.assert_allclose(actual, values[base + "restore"], rtol=0, atol=1e-8)
        for j, arm in enumerate(ARMS[:4]):
            state = values["states_" + str(i)][j]
            logits = state @ values[f"param_{i}_{arm}_3"] + values[f"param_{i}_{arm}_4"]
            high = 1 / (1 + np.exp(-logits[:, 0]))
            exp = np.exp(logits[:, 1:] - logits[:, 1:].max(axis=1, keepdims=True))
            pred = np.column_stack((high, exp / exp.sum(-1, keepdims=True)))
            np.testing.assert_allclose(
                pred, values[f"predictions_{i}"][j], rtol=0, atol=1e-12
            )


def gates(scores):
    hidden = scores["hidden"]
    checks = {
        "current": hidden["current"] < 0.25,
        "timing": hidden["timing"] < 0.625,
        "vsReset": hidden["current"] < scores["reset"]["current"],
    }
    primary = all(checks.values())
    wins = {
        arm: {f: hidden[f] < scores[arm][f] for f in ("current", "timing")}
        for arm in CONTROLS
    }
    return {
        **checks,
        "primary": primary,
        "wins": wins,
        "pass": primary and all(all(v.values()) for v in wins.values()),
    }


def study(i, data, src):
    return study_values(*load(i + 1), data, src)


def study_values(doc, values, data, src):
    audit(doc, src, values)
    np.testing.assert_array_equal(values["grid"], data["grid"])
    results = []
    raw = []
    for j in range(3):
        q, direct = policy.controls(data, j)
        candidates = [*values[f"predictions_{j}"], direct]
        scores = {}
        traces = []
        for key, p in zip(ARMS, candidates, strict=True):
            scores[key], trace = policy.score(p, q, data)
            traces.append(trace)
        results.append({"fit": q.tolist(), "arms": scores, **gates(scores)})
        raw.append(np.stack(traces))
    means = {
        arm: {
            f: float(np.mean([r["arms"][arm][f] for r in results]))
            for f, v in results[0]["arms"][arm].items()
            if isinstance(v, (float, int))
        }
        for arm in ARMS
    }
    return {
        "seeds": results,
        "means": means,
        "primary": all(r["primary"] for r in results),
        "pass": all(r["pass"] for r in results),
    }, np.stack(raw)


def report():
    src, data = load(0)
    oracle, oracle_trace = policy.oracle(data)
    doc = {
        "run": 5631,
        "registration": REG,
        "sources": LOCKS,
        "oracle": oracle,
        "arms": ARMS,
        "trace": policy.TRACE_FIELDS,
        "axes": "seed arm grid traceField",
    }
    raw = {"grid": data["grid"], "oracle": oracle_trace}
    for i, name in enumerate(MODELS):
        doc[name], raw[name] = study(i, data, src["raw"])
    np.testing.assert_array_equal(raw["qwen"][:, -1], raw["gemma"][:, -1])
    for k in ("primary", "pass"):
        doc[k] = all(doc[m][k] for m in MODELS)
    return doc, raw


def save(doc, raw):
    values = {
        "run": 5631,
        "registration": REG,
        "arms": ARMS,
        "fields": policy.TRACE_FIELDS,
        **raw,
    }
    if not RAW.exists():
        with RAW.open("xb") as fp:
            np.savez_compressed(fp, **values)
    with np.load(RAW) as f:
        if set(f.files) != set(values):
            raise ValueError("Missing trace")
        for k, v in values.items():
            np.testing.assert_array_equal(v, f[k])
    doc["raw"] = sha(RAW)
    data = (
        json.dumps(doc, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    )
    if not DEST.exists():
        with DEST.open("x") as fp:
            fp.write(data)
    if data != DEST.read_text():
        raise ValueError("Changed scores")
    print(sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    save(*report())

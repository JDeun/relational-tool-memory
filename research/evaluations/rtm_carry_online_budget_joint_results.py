"""Independently tabulate the registered R4920 and R4955 predictions and gates."""

import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("research/results")
HEAD = "b40553d89a88e199d022d0ef39370620e4953acd"
PRIMARY = "2a280975eda6c2595a574c7f3ce2fb14ab76fd0dee731d55b486c510a842ab04"
SUPPLEMENT = "7217046d73ad4e29cd3f7b2ad4365b6dbd05f5bce3503ecbbecf101791e86758"
ARMS = ["Qwen4388", "Gemma4388", "Qwen4476"]
CONDITIONS = [f"{e}/{s}" for e in ("shifted", "usual") for s in ("alarm", "fourth")]


def path(n):
    return ROOT / f"rtm-autoresearch-{n}"


def sha(n):
    return hashlib.sha256(path(n).read_bytes()).hexdigest()


def read(n):
    return json.loads(path(n).read_text())


def verify(trial, manifest):
    assert (
        trial["methods"] == manifest["methods"]
        and trial["candidates"] == manifest["candidates"] == ARMS
    )
    assert trial["draws"] == manifest["draws"] == 20000 and trial["seeds"] == manifest[
        "seeds"
    ] == [492001, 492002]
    assert trial["publication"] == HEAD and len(trial["panels"]) == 4
    names = trial["methods"]
    assert len(names) == len(set(names)) == 15 and names[:8] == [
        "internal",
        "direct",
        "relationOff",
        "linearized",
        "mlp",
        "untied",
        "F",
        "first",
    ]
    keys = sorted(trial["means"])
    assert len(keys) == 24 and len(trial["tests"]) == 168
    table = np.array([[p["rows"][k]["means"] for k in keys] for p in trial["panels"]])
    assert (
        table.shape == (4, 24, 3, 15)
        and not table[..., 7].any()
        and np.isfinite(table).all()
    )
    means = table.mean(0)
    np.testing.assert_array_equal(means, [trial["means"][k]["means"] for k in keys])
    selected = np.array([keys.index(k + "/all") for k in CONDITIONS])
    guard = np.array([i for i in range(24) if i not in selected])
    data = {}
    for i, arm in enumerate(ARMS):
        x = means[selected][:, i]
        losses = (means[guard][:, i] < 0).sum(0)
        positive = []
        for j, c in enumerate(CONDITIONS):
            for m, method in enumerate(names[1:], 1):
                key = f"{c}/{arm}/{method}"
                contrast = trial["tests"][key]
                assert abs(x[j, 0] - x[j, m] - contrast["mean"]) < 1e-14
                if contrast["lower"] is None:
                    assert trial["critical"] is None
                else:
                    assert (
                        abs(
                            contrast["mean"]
                            - trial["critical"] * contrast["se"]
                            - contrast["lower"]
                        )
                        < 1e-14
                    )
                    if contrast["lower"] > 0:
                        positive.append(key)
        decision = trial["decisions"][arm]
        assert losses.tolist() == decision["losses"] and decision["positive"] == len(
            positive
        )
        ok = len(positive) == 56 and not losses[0]
        assert decision["pass"] == bool(ok)
        data[arm] = {
            "main": x[:, 0].tolist(),
            "vsFixed": (x[:, 0] - x[:, 6]).tolist(),
            "wins": {
                m: int((x[:, 0] > x[:, j]).sum()) for j, m in enumerate(names[1:], 1)
            },
            "both": int((x[:, :1] > x[:, 1:3]).all(1).sum()),
            "lost": [keys[k] for k in guard if means[k, i, 0] < 0],
            "positive": positive,
            "pass": bool(ok),
            "averages": dict(zip(names, x.mean(0).tolist(), strict=True)),
            "losses": dict(zip(names, losses.tolist(), strict=True)),
        }
    return data, table


def report():
    a, b = "4912-odds-commitment.json", "4940-correction-commitment.json"
    assert sha(a) == PRIMARY and sha(b) == SUPPLEMENT
    primary, second = read(a), read(b)
    first, last = "4920-odds-trial.json", "4955-correction-trial.json"
    x, y = read(first), read(last)
    assert (
        x["seal"] == second["source"]
        and second["primary"] == PRIMARY
        and y["manifest"] == SUPPLEMENT
    )
    assert (
        x["registration"] == primary["registration"]
        and y["registration"] == second["registration"]
    )
    assert x["requests"] == 65536 and x["histories"] == 1024
    assert x["sources"] == {
        str(i): sha(f"{i}-odds-outcomes.json.gz") for i in range(4854, 4886)
    }
    assert y["primary"] == sha(first) and y["jointTests"] == 336
    r, m = verify(x, primary)
    s, n = verify(y, second)
    for dst, src in [(8, 0), (9, 1), (10, 2), (11, 6)]:
        np.testing.assert_allclose(n[..., dst], m[..., src], atol=1e-14, rtol=0)
    if y["critical"] is not None:
        assert y["critical"] >= x["critical"] - 1e-12
        assert set(y["primaryJointLower"]) == set(x["tests"])
        for k, v in x["tests"].items():
            assert (
                abs(y["primaryJointLower"][k] - v["mean"] + v["se"] * y["critical"])
                < 1e-14
            )
    changes = {c: (np.array(s[c]["main"]) - r[c]["main"]).tolist() for c in ARMS}
    expectations = {
        "primaryShortBoth": sum(min(v["main"][:2]) > 0 for v in r.values()) >= 2,
        "primaryFewerLosses": len(r[ARMS[2]]["lost"])
        < r[ARMS[2]]["losses"]["original"],
        "primaryFixedWinsAtMostOne": all(v["wins"]["F"] <= 1 for v in r.values()),
        "primaryNoPass": not any(v["pass"] for v in r.values()),
        "secondaryOpposite": sum(
            min(t[:2]) > 0 and max(t[2:]) < 0 for t in changes.values()
        )
        >= 2,
        "secondaryFewerLosses": sum(len(s[c]["lost"]) < len(r[c]["lost"]) for c in ARMS)
        >= 2,
        "secondaryNoSweep": all(v["wins"]["F"] < 4 for v in s.values()),
        "secondaryNoPass": not any(v["pass"] for v in s.values()),
    }
    return {
        "publication": HEAD,
        "conditions": CONDITIONS,
        "sources": [sha(first), sha(last)],
        "predictions": expectations,
        "primary": r,
        "secondary": s,
        "secondaryMinusPrimary": changes,
        "jointPositivePrimary": [k for k, v in y["primaryJointLower"].items() if v > 0],
        "jointPositiveSecondary": [k for c in ARMS for k in s[c]["positive"]],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    print(json.dumps(report(), sort_keys=True, allow_nan=False, indent=2))

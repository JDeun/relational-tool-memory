"""R3251–3254. Hold first review fixed and test four second-review readers together."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_transfer as port
import rtm_carry_online_current_second_trial as primary
import torch

seal = primary.seal
gate = primary.gate
bounded = seal.frozen.bounded
a = primary.a
sha = seal.sha
TARGETS = ("error", "direct", "mixed", "mlp", "linearized")
SEEDS = (325401, 325402)
ROOT = port.ROOT
MODELS = ("0.8B", *port.FILES)
LOCK = ROOT / "rtm-autoresearch-3251-budget-lock.json"
RESULT = ROOT / "rtm-autoresearch-3246-second-trial.json"
REGISTRATION = "9fa666c3eb6f47d5a9cd410f3c270656cf91fad0"


def load():
    with np.load(port.SOURCE) as f, np.load(port.EXPORT) as export:
        for k, v in port.export().items():
            np.testing.assert_array_equal(export[k], v)
        scores = f["scores"]
        x = f["rows"]
        assert scores.shape == (10, 2, 256, 9)
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        assert not f["off"].any()
    yield "0.8B", scores, port.SOURCE
    for name, suffix in port.FILES.items():
        path = ROOT / ("rtm-autoresearch-" + suffix + ".npz")
        with np.load(path) as f:
            assert str(f["input"]) == sha(port.EXPORT) and str(f["backbone"]) == name
            assert tuple(f["names"]) == ("internal", "relationOff", "linearized")
            assert f["checks"].max() < 1e-8 and float(f["off_error"]) < 1e-8
            np.testing.assert_array_equal(f["ordinary"], [6, 0])
            raw = f["scores"]
            assert (
                raw.shape == (3, 2, 256, 9, 4)
                and np.isfinite(raw).all()
                and not raw[1].any()
            )
            reference = port.transfer.port
            revision = (
                reference.size.REVISION
                if name == "2B"
                else reference.port.MODELS[name][0]
            )
            assert str(f["revision"]) == revision
            fast = np.einsum(
                "...i,ij,...j->...", x[..., 0, :], f["compact"][3], x[..., 1, :]
            )
            np.testing.assert_allclose(raw[2, ..., 3], fast, rtol=0, atol=1e-10)
            z = scores.copy()
            z[a.TARGET] = raw[0, ..., 3]
            z[a.NAMES.index("linearized")] = raw[2, ..., 3]
            yield name, z, path


def decision(z):
    digest = hashlib.sha256()
    for t in range(2):
        for i in range(0, 256, 32):
            subset = z[:, t, i : i + 32]
            win, _ = bounded.decisions(subset)
            off = np.log(subset[a.BASE] + 1e-5)
            error = off[a.I, :, None] - off[a.J, None, :]
            np.testing.assert_array_equal((np.sign(error) + 1) / 2, win[a.BASE])
            digest.update((win * 2).astype("uint8").tobytes())
    return digest.hexdigest()


def manifest():
    files = [port.WEIGHTS, port.EXPORT, seal.SEAL, Path(port.__file__), Path(__file__)]
    models = {}
    for name, z, path in load():
        files.append(path)
        models[name] = {"scores": sha(path), "decisions": decision(z)}
    return {
        "run": 3251,
        "registration": REGISTRATION,
        "models": models,
        "seeds": SEEDS,
        "controls": TARGETS,
        "files": {p.name: sha(p) for p in files},
        "primary": seal.panel.digest(json.loads(seal.SEAL.read_text())),
    }


def score(z, diff, mask):
    effects = []
    rows = {}
    changed = {}
    for i, env in enumerate(gate.prior.ENVS):
        sl = slice(i * 128, (i + 1) * 128)
        contrasts = []
        for t, s in enumerate(primary.SCHEDULES):
            tag = f"{env}/{s}"
            groups = []
            for h in range(sl.start, sl.stop, 32):
                x = z[:, t, h : h + 32]
                win, _ = bounded.decisions(x)
                groups.append(a.integrate(x, diff[t, h : h + 32], win))
            gains = np.concatenate([r[0] for r in groups], axis=1)
            jack = np.concatenate([r[1] for r in groups], axis=1)
            changed[tag] = float(np.mean([r[2][0] for r in groups]))
            for k, v in mask.items():
                idx = v[sl]
                assert idx.any()
                values = gains[:, idx].mean(-1)
                rows[f"{tag}/{k}"] = {
                    name: float(values[a.NAMES.index(name)])
                    for name in ("internal", *TARGETS)
                }
            for k in TARGETS:
                delta = jack[a.TARGET] - jack[a.NAMES.index(k)]
                check = rows[tag + "/all"]
                assert abs(delta.mean() - check["internal"] + check[k]) < 1e-14
                contrasts.append(delta)
        effects.append(np.stack(contrasts, axis=1))
    return np.stack(effects), rows, changed


def compare(items, key, doc):
    assert json.loads(LOCK.read_text()) == json.loads(json.dumps(manifest()))
    main = json.loads(RESULT.read_text())
    assert main["seal"] == key
    labels = []
    for item in items:
        v = item["version"]
        path = seal.target(v)
        assert sha(path) == main["sources"][str(v)]
        labels.append(primary.decode(item, seal.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(x) for x in zip(*labels, strict=True)]
    mask = primary.masks(y, phase, items)
    diff = (doc["one"] - y[:, None, :]) ** 2 - (
        doc["pairs"][:, :, :, 5] - y[:, None, :]
    ) ** 2
    effects = []
    models = {}
    for name, z, _ in load():
        delta, rows, changed = score(z, diff, mask)
        effects.append(delta)
        if name == "0.8B":
            for tag, v in rows.items():
                for k, w in v.items():
                    assert abs(main["rows"][tag]["mean"][k] - w) < 1e-15
        models[name] = {
            "rows": rows,
            "changed": changed,
            "protected": sum(
                v["internal"] >= 0
                for tag, v in rows.items()
                if not tag.endswith("/all")
            ),
        }
    x = np.stack(effects, axis=2)
    assert x.shape == (2, 128, 4, 10)
    samples = []
    for i, seed in enumerate(SEEDS):
        draws = np.random.default_rng(seed).multinomial(32, [1 / 32] * 32, (20000, 4))
        samples.append(draws.reshape(20000, 128) @ x[i].reshape(128, 40) / 128)
    mu = x.mean(1).ravel()
    critical, lower = gate.prior.rep.panel.trial.previous.simultaneous.simultaneous(
        mu, np.column_stack(samples)
    )
    names = [
        (name, f"{env}/{s}/{k}")
        for env in gate.prior.ENVS
        for name in MODELS
        for s in primary.SCHEDULES
        for k in TARGETS
    ]
    assert len(names) == len(mu) == 80
    for j, (name, tag) in enumerate(names):
        models[name].setdefault("contrasts", {})[tag] = {
            "mean": float(mu[j]),
            "lower": None if lower is None else float(lower[j]),
        }
    for v in models.values():
        assert len(v["contrasts"]) == 20
        v["pass"] = v["protected"] == 20 and all(
            row["lower"] is not None and row["lower"] > 0
            for row in v["contrasts"].values()
        )
    return {
        "run": 3254,
        "models": models,
        "critical": critical,
        "commitment": sha(LOCK),
        "primary": sha(RESULT),
        "seeds": SEEDS,
        "draws": 20000,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1:] == ["--lock"]:
        assert not RESULT.exists() and not any(
            seal.target(v).exists() for v in seal.VERSIONS
        )
        record = manifest()
        with LOCK.open("x") as f:
            print(json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=f)
        print(sha(LOCK))
    else:
        assert len(sys.argv) == 1
        print(
            json.dumps(compare(*seal.load()), sort_keys=True, indent=2, allow_nan=False)
        )

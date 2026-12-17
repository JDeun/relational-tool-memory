"""R1085–92. Bind all predictions, dependencies and evaluation before target requests."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_audit_forecast as forecasts
import rtm_age_confirm_internal as runtime
import rtm_age_confirm_transfer_score as review
import rtm_age_panel_seal as old
import torch

plan, b, digest, root = forecasts.plan, forecasts.b, forecasts.digest, forecasts.root
signed = forecasts.signed
MODELS = review.models.MODELS
raw, sha = old.raw, old.sha
FORECASTS = root / "rtm-autoresearch-1085-internal.json.gz"
SEAL = root / "rtm-autoresearch-1085-commitment.json"


def target(v):
    return root / f"rtm-autoresearch-{v}-audit-outcomes.json.gz"


def inputs():
    doc = b.fresh.read(plan.PLAN)
    data = b.fresh.read(forecasts.HELD)
    direct = b.fresh.read(forecasts.FORECASTS)
    assert digest(data) == runtime.PANEL and data["source"] == runtime.TRAINING
    assert set(data["held"]) == {"x"} and data["forecasts"] == digest(direct)
    assert digest(doc) == direct["plan"] == signed.LOCK
    assert direct["raw"] == digest(b.fresh.read(signed.RAW))
    items = doc["entries"]
    assert tuple(e["version"] for e in items) == plan.VERSIONS
    ids = [s for e in items for s in plan.panel.attempts(e)]
    assert len(set(ids)) == len(ids) == 16384 and digest(sorted(ids)) == doc["ids"]
    prior = plan.history()
    assert prior.isdisjoint(ids) and digest(sorted(prior)) == doc["prior"]
    valid = np.array([e["matched"] for e in items], bool)
    assert (valid.reshape(8, 2, 16).sum(2) == 8).all()
    for i, e in enumerate(items):
        p = e["predictions"]
        new = {k: v[i] for k, v in direct["predictions"].items()}
        assert len(p) == 17 and len(new) == 16 and not p.keys() & new.keys()
        p.update(new)
        for v in new.values():
            np.testing.assert_array_equal(
                np.asarray(v)[~valid[i]], np.asarray(p["ignore"])[~valid[i]]
            )
    x = np.asarray(data["held"]["x"]).reshape(2, 128, 64, 16)
    base = np.stack(
        [np.asarray(direct["predictions"][k])[valid] for k in ("reassess", "both")]
    )
    np.testing.assert_allclose(
        forecasts.forecast(x, np.zeros(16384)), base, rtol=0, atol=1e-10
    )
    return items, x, base, doc["ids"]


def internal(items, x, base):
    same = (x[0] == x[1]).all(-1).ravel()
    results = {}
    for m in MODELS:
        _, responses, meta = review.verify(
            m, b.fresh.read(raw(1085, m)), raw(1075, m), panel_digest=runtime.PANEL
        )
        for k in ("frozen", "learned", "residual"):
            left, right = responses[k].reshape(2, -1)
            meta["checks"]["unchanged_" + k] = float(abs(left - right)[same].max())
        z = forecasts.forecast(x, responses["residual"])
        for name in ("removed", "retracted", "currentOnly", "restored"):
            pred = forecasts.forecast(x, responses[name])
            expected = z if name == "restored" else base
            meta["checks"][name + "Forecast"] = float(abs(pred - expected).max())
        valid = (
            meta["parentValid"]
            and meta["ordinary"]
            and max(meta["checks"].values()) <= 1e-6
        )
        off = forecasts.forecast(x, responses["removed"])[1]
        estimates = {
            n: forecasts.expand(items, p).tolist()
            for n, p in (("before", z[0]), ("after", z[1]), ("disabled", off))
        }
        results[m] = meta | {"valid": valid, "predictions": estimates}
    return results


def paths():
    folder = Path(__file__).resolve().parent
    files = {p for p in old.paths() if p.suffix == ".py"}
    files.update(
        folder / f"rtm_age_{n}.py"
        for n in (
            "audit_fresh",
            "audit_plan",
            "audit_signed",
            "audit_forecast",
            "audit_seal",
            "audit_trial",
            "audit_evaluate",
            "confirm_internal",
            "confirm_transfer",
            "confirm_transfer_score",
            "confirm",
            "confirm_signed",
            "dependence",
            "dependence_direct",
            "active_fit",
            "condition",
            "compact",
            "reassess",
            "audit_early",
        )
    )
    files.update(
        [
            Path(signed.checks.__file__),
            Path(review.models.__file__),
            plan.PLAN,
            signed.RAW,
            forecasts.FORECASTS,
            forecasts.HELD,
            forecasts.direct.PATH,
            forecasts.frozen.source.PATH,
            FORECASTS,
        ]
    )
    files.update(raw(v, m) for v in (1075, 1085) for m in MODELS)
    return sorted({p.resolve() for p in files})


def load(create=False):
    items, x, base, ids = inputs()
    if create:
        assert not SEAL.exists() and not FORECASTS.exists()
        assert not any(target(v).exists() for v in plan.VERSIONS)
    models = internal(items, x, base)
    if create:
        b.fresh.write(FORECASTS, models)
    assert models == b.fresh.read(FORECASTS)
    files = paths()
    hashes = {p.name: sha(p) for p in files}
    assert len(files) == len(hashes)
    data = {
        "runs": list(plan.VERSIONS),
        "attempts": ids,
        "observations": signed.LOCK,
        "held": runtime.PANEL,
        "internal": digest(models),
        "files": hashes,
    }
    key = digest(data)
    seal = {"commitment": key, "data": data}
    if create:
        with SEAL.open("x") as stream:
            json.dump(seal, stream, sort_keys=True, indent=2)
            stream.write("\n")
    assert json.loads(SEAL.read_bytes()) == seal
    return items, models, key


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--create", action="store_true")
    print(load(parser.parse_args().create)[2])

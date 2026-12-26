"""R1495. Measure nonadditivity of frozen writes without any provenance replies or outcomes."""

import numpy as np
import rtm_trust_receipt_delegate as gate
import rtm_trust_receipt_envelope as limit
import torch

old, scope, plan, b, digest = gate.old, gate.scope, limit.plan, gate.b, gate.digest


def combine(signals, key):
    s, e, r = [
        np.asarray(signals[key + s], float) for s in ("", "_episode", "_relation")
    ]
    assert e.shape == r.shape == s.shape and s.shape[-1] == 2
    assert np.isfinite([s, e, r]).all()
    return e + r, s - (e + r)


def compare(doc, selector, branches):
    key = "horizon" if doc["run"] == 1485 else old.PRIMARY
    candidate = gate.PRIMARY if doc["run"] == 1493 else key
    values = doc["signals"]
    s = np.array(values[key])
    add, gap = combine(values, key)
    selected = selector(values)
    assert selected == (doc["policies"] if doc["run"] == 1485 else doc["actions"])
    alt = selector(values | {key: add.tolist()})
    base, conditional = map(np.asarray, (branches["direct"], branches["conditional"]))

    def expand(row):
        if isinstance(row, list):
            a = np.asarray(row)
            row = {
                "actions": row,
                "branches": digest(plan.paths(base, conditional, a).tolist()),
            }
        return limit.expand(base, conditional, row)

    caps = limit.analyze(expand(selected[candidate]), expand(alt[candidate]))
    for k, x, y in zip(
        ("usual", "shifted"), np.split(s, 2), np.split(gap, 2), strict=True
    ):
        assert np.linalg.norm(x) > 0
        caps[k].update(
            {
                "maxAbs": float(abs(y).max()),
                "rms": float(np.mean(y * y) ** 0.5),
                "relativeNorm": float(np.linalg.norm(y) / np.linalg.norm(x)),
            }
        )
    return {
        "source": digest(doc),
        "additive": alt[candidate],
        "signal": digest(add.tolist()),
        "panels": caps,
    }


def run():
    ext = limit.extra
    state = b.fresh.read(ext.main.data.DATA)
    new = b.fresh.read(ext.main.PATH)
    previous = b.fresh.read(plan.PATH)
    horizon = b.fresh.read(ext.PATH)
    scope_input = b.fresh.read(scope.PATH)
    immediate = b.fresh.read(old.PATH)
    delegate = b.fresh.read(gate.PATH)
    assert (
        digest(horizon)
        == "e4c51bdba66121c4949162c04d7aac51bdbbc4b9aa725d050454a15ae0c55ff9"
    )
    assert (
        digest(new)
        == "3d7653bf4c4a07459d9bff39e9ebe9cf6af7e895648374d2a7a4368ad415a147"
    )
    assert digest(state) == horizon["inputs"] == new["inputs"]
    assert digest(scope_input) == old.LOCK and digest(immediate) == gate.LOCK
    assert (
        digest(delegate)
        == "f737e1ad08c615b77660f75da9360bc58b679fb550cd5b92f0940fffe130799b"
    )
    assert (
        digest(previous)
        == "bf2f96f2b28c478aa35d5962c1961f3a54e925bd71486bf0f44765e1e61c2eac"
    )
    raw = ext.main.data.flatten(state["entries"])
    return {
        "run": 1495,
        "newTargets": 0,
        "reports": {
            "horizon": compare(
                horizon, lambda signals: ext.decisions(raw, signals), new
            ),
            "scope": compare(
                immediate,
                lambda signals: old.decisions(scope_input["held"], signals),
                previous,
            ),
            "delegate": compare(
                delegate, lambda signals: gate.decide(scope_input, signals)[1], previous
            ),
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(run())

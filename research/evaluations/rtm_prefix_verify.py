"""Replay R5865–5886 on CPU using archived frozen-backbone reads and fresh tool calls."""

import json

import numpy as np
import rtm_identifier_verify as replay
import rtm_prefix_blend_score as extra
import rtm_prefix_bounds as bounds
import rtm_prefix_center_score as fitted
import rtm_prefix_data as pilot
import rtm_prefix_locks as locks
import rtm_prefix_reach_score as position
import rtm_prefix_scope_score as scope_test
import rtm_prefix_signal as signal

score = signal.score
plan = score.plan
io = plan.io
PILOT = "6677c60d7d7f75b0863600fdce7ce672b0619aeddc8a4163f25d743771334745"
SMALL = (
    "5038ca24637ef503e5cee6474bd80450917539520a71619f2c464e07b25d0e65",
    "099490c68a618869c76c5c33c54823fe2eb6e0e21cf2041bad0bdf191e7c85ca",
)
SIGNAL = locks.PINS.get(5875)
FINAL = locks.PINS.get(5877)


def cache(i, name):
    path = plan.data.file(5866 + i, "cache-" + name)
    a = io.load(path, SMALL[i])
    m = json.loads(path.read_text())
    assert m["run"] == 5866 + i and m["name"] == name and m["source"] == PILOT
    assert m["registration"] == pilot.REG and m["ordinary"] == [6, 0] and m["pass"]
    logits = a["full"]
    diff = np.max(abs(logits - a["cached"]), axis=1)
    h = a["hidden"].astype(float)
    rel = np.linalg.norm(h - a["splitHidden"], axis=1) / np.linalg.norm(h, axis=1)
    np.testing.assert_array_equal(diff, a["error"])
    np.testing.assert_allclose(rel, a["relative"], rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(logits.argmax(1), a["cached"].argmax(1))
    assert (
        not a["changed"].any() and a["restored"].all() and a["restored"].shape == (8,)
    )
    assert (
        m["maxError"] == diff.max() <= 0.001
        and m["maxRelative"] <= 0.0002
        and rel.max() <= 0.0002
    )
    assert a["counts"].sum() == len(a["tokens"])
    print(path.name, SMALL[i])


def reads(i, name):
    table, mem = plan.load(i)
    for n, kind, sha in [
        (5869, "table", plan.TABLE[i]),
        (5871, "attention", plan.ATTENTION[i]),
    ]:
        path = plan.data.file(n + i, kind + "-" + name)
        m = json.loads(path.read_text())
        assert m["run"] == n + i
        if kind == "table":
            assert m["groups"] == 56 and m["maxError"] == max(
                m["firstGroupErrors"].values()
            )
            assert (
                m["originalTokens"]
                == table["lengths"].sum()
                == 4 * m["prefixTokens"] + m["suffixTokens"]
            )
            assert (
                m["cachedTokens"]
                == m["originalTokens"] - m["reusedTokens"] + m["paddingTokens"]
            )
        else:
            assert len(mem["tokens"]) == mem["lengths"].sum() == len(mem["margins"])
            assert len(mem["recordTokens"]) == mem["recordLengths"].sum()
            assert mem["keys"].nbytes == m["keyBytes"] and mem["keys"].shape == (
                56,
                len(mem["value"]),
            )
            assert len(set(mem["recordIds"])) == 56
            assert np.isfinite(mem["keys"]).all() and np.isfinite(mem["value"]).all()
            links = plan.pred.ridge.grouped(mem["links"], plan.data.old.orders()[1])
            np.testing.assert_array_equal(links[:, 0], links[:, 1, ::-1])
            assert (links[:, 0, 0] != links[:, 0, 1]).all()
            np.testing.assert_array_equal(np.unique(links), np.arange(56))
            signal.blend.read_margin(mem)
        print(path.name, sha)


def main():
    replay.compare(pilot.DEST, PILOT, pilot.report()[1])
    _, old, _, x = plan.data.report()
    replay.compare(plan.data.DEST, score.OBS, old)
    replay.compare(plan.data.TEXT, plan.SOURCE, x)
    for i, name in enumerate(plan.MODELS):
        cache(i, name)
        reads(i, name)
    assert extra.blend.LOCK == score.LOCK and signal.LOCK == extra.PRIMARY
    reports = [
        (plan, score.LOCK),
        (extra.blend, extra.LOCK),
        (scope_test.scope, scope_test.frozen.GRID),
        (scope_test.frozen, scope_test.LOCK),
        (bounds, locks.PINS.get(5881)),
        (score, signal.LOCK),
        (signal, SIGNAL),
        (extra, FINAL),
        (scope_test, locks.PINS.get(5880)),
        (position.candidate, position.LOCK),
        (position, "fd541b10882d665ce2916c2ffa31ca305f988668887270fa627dd5a4a47af5ff"),
        (fitted.frozen, fitted.LOCK),
        (fitted, locks.PINS[5886]),
    ]
    for module, digest in reports:
        meta, current = module.report()
        replay.compare(module.DEST, digest, current)
        old = json.loads(module.DEST.read_text())
        for k in (
            "run",
            "registration",
            "adopt",
            "decisions",
            "reaches",
            "headers",
            "signals",
            "arms",
            "models",
            "rules",
            "columns",
        ):
            if k in meta:
                assert json.loads(json.dumps(meta[k])) == old[k]
        if module is score:
            cap = io.load(bounds.DEST, locks.PINS[5881])
            actual = current["delta"][:, :, 1:3]
            assert (actual >= cap["lower"] - 1e-12).all() and (
                actual <= cap["upper"] + 1e-12
            ).all()
            labels = current["truth"][0, 0].astype(int)
            exact = np.take_along_axis(
                cap["gain"], labels[None, None, None, :, None], axis=-1
            )
            np.testing.assert_allclose(
                actual, exact.mean(axis=(-2, -1)), atol=1e-12, rtol=0
            )
        if module is scope_test:
            ref = io.load(score.DEST, signal.LOCK)
            for k in ("truth", "targets"):
                np.testing.assert_array_equal(ref[k], current[k])
        if "mean" in meta:
            np.testing.assert_allclose(meta["mean"], old["mean"], rtol=0, atol=1e-10)
    print(
        f"Verified {3 + 3 * len(plan.MODELS) + 1 + len(reports)} archives and replayed the decisions. No model inference."
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()

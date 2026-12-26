"""Freeze shared verification decisions before any intervention or target observation."""

import json

import numpy as np
import rtm_failure_log_blind as blind
import rtm_failure_log_packed as packed
import rtm_failure_log_transfer as transfer

io, kern = packed.io, transfer.kern
REG = blind.REG
LOCK = "9a26021e46c3bab73e4f75a0c99eda847450b650"
SOURCES = (
    "0e7d57ae80cd366926248da27b14aab6ff95ecc4fd3dd48ba501909cfdb10d78",
    "4cf6ecfaff5698d98171be78634dea8e4760e65d62865f36d300986767dedc72",
)
DATA = "0187ea499c0fe2ff743f0ddfca5499995a4d2b5525720c1f374122a340db1fd6"
PUBLIC = "63a3eec83a053c1ecfd9a2b6219dd4e81586ecb8b4db4bbd9eef4aa414606f51"
MODELS = ("qwen", "gemma")
DEST = io.ROOT / "rtm-autoresearch-5825-failure-log-plan.json"


def read():
    inputs = io.load(packed.DEST, DATA)
    tables = []
    for j, name in enumerate(MODELS):
        f = DEST.with_name(
            f"rtm-autoresearch-{5824 + j}-failure-log-inject-{name}.json"
        )
        rows = io.load(f, SOURCES[j])
        meta = json.loads(f.read_text())
        if (
            meta["source"] != DATA
            or meta["registration"] != REG
            or meta["name"] != name
            or tuple(meta["arms"]) != kern.ARMS
            or not (rows["errors"] < 1e-8).all()
        ):
            raise ValueError("Unknown representation")
        h = kern.features(inputs[name], rows["corners"], rows["permuted"])
        np.testing.assert_allclose(h, rows["projected"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            kern.learn(inputs["calibration"], h), rows["table"], rtol=0, atol=1e-8
        )
        tables.append(rows["table"])
    np.testing.assert_allclose(tables[0][7:], tables[1][7:], rtol=0, atol=1e-10)
    return np.stack(tables)


def report():
    tables = read()
    public = io.load(blind.DEST, PUBLIC)
    if set(public) != {"flags", "tool", "history", "log"} or public["tool"].min() < 4:
        raise ValueError("Unexpected test column or training tool")
    rows = [transfer.plan(public, t) for t in tables]
    arrays = {k: np.stack([r[k] for r in rows]) for k in rows[0]}
    for a in arrays.values():
        np.testing.assert_allclose(a[0, 7:], a[1, 7:], atol=1e-9, rtol=0)
    delta = abs(arrays["reliability"][:, 0] - arrays["damaged"][:, 0]).max(-1)
    np.testing.assert_array_equal(
        arrays["pay"], arrays["checkRisk"] < arrays["skipRisk"]
    )
    return (
        {
            "run": 5825,
            "registration": REG,
            "lock": LOCK,
            "source": PUBLIC,
            "features": SOURCES,
            "models": MODELS,
            "arms": kern.ARMS,
            "damaged": delta.tolist(),
            "restored": 0,
            "axes": "model,arm,batch; pay=shared order probe; posterior=probability order preserved; damaged=last flag flipped",
        },
        arrays,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())

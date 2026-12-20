"""Verify pinned context archives and replay CPU readouts, decisions and in-memory tool checks."""

import json

import numpy as np
import rtm_context_novel_score as final
import rtm_context_plain_plan as plain

gate = final.gate
source = gate.source
plan = source.plan
io = plan.io
FINAL = "776e9caac1b0acd9b9c9ec70deb24812fc30c2e0fd06efe0153ddfa8f5570a7c"


def match(saved, computed):
    if saved.keys() != computed.keys():
        raise ValueError("Different result columns")
    for key, a in saved.items():
        b = np.asarray(computed[key])
        if a.shape != b.shape:
            raise ValueError(key)
        if a.dtype.kind == "f":
            np.testing.assert_allclose(
                a, b, rtol=1e-10, atol=1e-10, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(a, b, err_msg=key)


def check(path, sha, arrays):
    match(io.load(path, sha), arrays)
    print(path.name, sha, flush=True)


def main():
    data = plan.data
    for module, old, text in (
        (data, source.trial.OLD, plan.SOURCE),
        (final.data, final.OLD, final.frozen.TEXT),
    ):
        _, obs, _, cases = module.report()
        check(module.DEST, old, obs)
        check(module.TEXT, text, cases)
    for i, locks in enumerate((plan.BIND, plain.SOURCES)):
        parts = [plan.compute(j, i, h) for j, h in enumerate(locks)]
        check(
            plan.file((5843, 5846)[i], "plan"),
            source.LOCKS[i],
            {k: np.stack([v[k] for v in parts]) for k in parts[0]},
        )
    check(source.DEST, gate.OLD, source.report()[1])
    check(gate.DEST, final.frozen.GATE, gate.report()[1])
    check(final.frozen.DEST, final.PRED, final.frozen.report()[1])
    meta, arrays = final.report()
    check(final.DEST, FINAL, arrays)
    if meta["adopt"] != json.loads(final.DEST.read_text())["adopt"]:
        raise ValueError("Decision drift")
    print(json.dumps(meta["summary"], indent=2))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()

"""R3450. Replay R3246 and verify every R3372 forecast, assignment and score."""

import json

import numpy as np
import rtm_carry_online_budget_matched as matched
import rtm_carry_online_budget_trial as trial
import rtm_carry_online_budget_trial_checks as checks
import torch

seal = trial.seal
reader = seal.frozen
cause = reader.cause


def replay():
    with np.load(reader.old.data.PATH) as f, np.load(reader.old.PATH) as g:
        d, z = dict(f), dict(g)
    old, docs = cause.validate()
    early, late, use = reader.inputs(d, z)
    expected = docs[0]["unique"][docs[0]["index"][1]].reshape(early.shape)
    np.testing.assert_array_equal(early, expected)
    second = docs[1]
    i, t, h, p = second["positions"]
    earlier = expected.copy()
    earlier[t[i == 1], h[i == 1], p[i == 1]] = second["unique"][
        second["index"][i == 1]
    ].reshape(-1, 2, 8)
    np.testing.assert_array_equal(late, earlier)
    # Future predictions cannot affect either read.
    for clock, level in [
        (d["steps"][:, 5] + 2, 0),
        (np.maximum(d["steps"][:, 5] + 2, d["steps"][:, 6]), 1),
    ]:
        future = np.arange(64) > clock[:, None, None]
        mod = {
            **z,
            "one": np.where(future, 0.0, z["one"]),
            "pairs": np.where(future[:, :, None], 0.0, z["pairs"]),
        }
        np.testing.assert_array_equal(
            reader.inputs(d, mod)[level], (early, late)[level]
        )
    z.update(reader.compact(d, z))
    for stage, which in zip(("initial", "refresh"), docs, strict=True):
        mapping = {tuple(row): i for i, row in enumerate(which["unique"])}
        idx = [mapping[tuple(row)] for row in z[stage + "_unique"]]
        scores = []
        for path in reader.weights():
            with np.load(path) as f:
                scores.append(
                    np.stack([f[stage + "_" + kind][idx] for kind in seal.NAMES[:6]])
                )
        z[stage + "_scores"] = np.stack(scores)
    doc = seal.extract(d, z)
    print("max prefix error", seal.commitments(d, doc)["prefixMax"])
    np.testing.assert_allclose(doc["prob"], old["weight"][-1, :, 0], atol=1e-15, rtol=0)
    for i, seed in enumerate(reader.SEEDS):
        first, last, _ = cause.read(seed, docs)
        for k, expected in (("first", first), ("last", last)):
            np.testing.assert_array_equal(doc[k][i], expected[:, 1])
    y = old["targets"][-1].astype(int)
    mask = dict(zip(cause.data.PHASES, old["masks"][-1], strict=True))
    ref = json.loads(reader.SCORE.read_text())["average"]["rows"]
    scored = trial.score(doc, y, mask)
    checks.check(doc, y, mask, scored)
    print(
        "receipt split max error",
        matched.evaluate(doc, y, d["flips"], scored)["maxError"],
    )
    diffs = []
    for key, output in scored["rows"].items():
        expected = ref["3246/" + key]
        diffs.extend(abs(np.array(list(output["mean"].values())) - expected))
    assert len(diffs) == 240 and max(diffs) < 1e-15
    assert [
        v for v in seal.VERSIONS if seal.target(v).exists()
    ] == [] or seal.SEAL.exists()
    print(
        "reproduced",
        int(use.sum()),
        "refresh histories and",
        len(diffs),
        "scores, max difference",
        max(diffs),
    )
    print("prospective files", len(seal.dependencies()))


if __name__ == "__main__":
    torch.set_num_threads(1)
    replay()

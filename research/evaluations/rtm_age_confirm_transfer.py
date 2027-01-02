"""R1081–82. Transfer frozen slot corrections to one jointly conditioned history."""

import numpy as np
import rtm_age_condition_score as audited
import rtm_age_dependence_score as comparison
import torch

study, direct = audited.study, comparison.direct
source, prev = direct.data, study.previous
b, digest, root = study.b, study.digest, study.root
PATH = root / "rtm-autoresearch-1081-inputs.json.gz"
FORECASTS = root / "rtm-autoresearch-1082-forecasts.json.gz"


def prepare():
    audit = b.fresh.read(study.PATH)
    assert digest(audit) == audited.LOCK and audit["source"] == prev.LOCK
    base = b.fresh.read(source.PATH)
    assert digest(base) == source.LOCK
    _, _, different, plans, _ = prev.load()
    idx = plans["immediate"][0].argmax(1)
    step = plans["immediate"][1][np.arange(len(idx)), idx]
    raw = b.fresh.read(prev.signed.RAW)
    old, new = [], []
    for j, (_, args) in enumerate(study.full.cases(range(20))):
        first, prior, rows, ledger, h = args
        t = step[j]
        bit = raw["entries"][j]["replies"][idx[j]]
        assert different[j, idx[j]] == (ledger[t] != bit)
        original = source.one(args)
        augmented = list(rows)
        augmented[t] = study.condition(rows[t], bit, 0.001)
        changed = source.one((first, prior, augmented, ledger, h))
        np.testing.assert_array_equal(changed[:t], original[:t])
        np.testing.assert_array_equal(source.one(args), original)
        old.append(original)
        new.append(changed)

    def reorder(rows):
        z = np.stack(rows)
        pair = z[:128].reshape(2, 2, 4, 8, 64, 16).transpose(0, 2, 3, 1, 4, 5)
        return np.concatenate([pair.reshape(128, 64, 16), z[128:]])

    np.testing.assert_array_equal(reorder(old), base["held"]["x"])
    np.testing.assert_allclose(
        2 * np.stack(new)[..., 9::2].sum(-1),
        audit["predictions"]["both"],
        rtol=0,
        atol=1e-10,
    )
    return {
        "run": 1081,
        "source": source.LOCK,
        "audit": audited.LOCK,
        "bridges": base["bridges"],
        "held": {"x": reorder(new).tolist()},
    }


def transfer(rows, mode, matrix):
    fn = direct.old.model.linear if mode == "linear" else direct.old.model.bilinear
    m, d, _ = direct.fit.inputs(
        direct.hide_fault(rows).tolist() if mode == "hidden" else rows,
        "cpu",
        mode == "reverse",
    )
    w = torch.tensor(matrix, dtype=torch.float32)
    assert w.shape == (8, 8) and w.isfinite().all() and w.count_nonzero() > 0
    s = fn(m, d, w).sigmoid() - 0.5
    assert not s[::64].any() and not s[~d.any(-1)].any()
    return s.numpy()


def apply(doc):
    base = b.fresh.read(source.PATH)
    earlier = b.fresh.read(direct.PATH)
    assert (
        digest(earlier) == comparison.LOCK
        and digest(base) == source.LOCK == doc["source"]
    )
    assert doc["audit"] == audited.LOCK and set(doc["held"]) == {"x"}
    before, after = base["held"]["x"], doc["held"]["x"]
    unchanged = (np.asarray(before) == np.asarray(after)).all(-1).ravel()
    outputs = {}
    for mode in ("linear", "bilinear", "reverse", "hidden"):
        row = earlier["outputs"]["slot_" + mode]
        s0 = transfer(before, mode, row["matrix"])
        np.testing.assert_array_equal(s0, row["s"])
        s = transfer(after, mode, row["matrix"])
        np.testing.assert_array_equal(s[unchanged], s0[unchanged])
        p = direct.predict(after, s)
        outputs["audit_" + mode] = {
            "s": s.tolist(),
            **{k: v.tolist() for k, v in p.items()},
        }
    return {
        "run": 1082,
        "source": digest(doc),
        "trained": comparison.LOCK,
        "outputs": outputs,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists() and not FORECASTS.exists()
    doc = prepare()
    predictions = apply(doc)
    for path, v in [(PATH, doc), (FORECASTS, predictions)]:
        b.fresh.write(path, v)
        print(path, digest(v))

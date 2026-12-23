"""R8531. Audit bindings, differences, restored writes and held-out decisions."""

import numpy as np
import rtm_repair_memodayanchor_data as data
from rtm_repair_memodayanchor_policy import view
from rtm_repair_memodayanchor_recount import check
from rtm_repair_memodayanchor_switch import decompose
from rtm_repair_memodaycontext_verify import audit


def difference(raw, public):
    prompts = np.concatenate([public["trainMarked"], public["marked"]])
    flipped = np.concatenate([public["trainOpposite"], public["opposite"]])
    # Independently match literal strings only after freezing every prediction.
    # Repeated destination permutations can yield the same marked wording.
    index = {s: i for i, s in enumerate(prompts)}
    if len(index) != 192 or set(index) != set(flipped):
        raise ValueError("Invalid role pairs")
    rev = np.array([index[s] for s in flipped])
    if not np.array_equal(rev < 128, np.arange(384) < 128):
        raise ValueError("Opposite crosses the train/test split")
    errors = []
    for k in ("h", "final"):
        marked, contrast = raw[k][1:]
        errors.append(np.abs(contrast - (marked - marked[rev])).max())
    if max(errors) > 0.003:
        raise ValueError("Difference not reproduced")
    np.testing.assert_allclose(
        raw["logits"][1, :, 3], raw["logits"][2, :, 3], rtol=0, atol=0.003
    )
    return np.array(errors)


def report():
    public, orders, one, two, locked, grade = map(data.read, range(8525, 8531))
    pred = locked["prediction"]
    recount = check(public, orders, pred)
    np.testing.assert_allclose(
        recount,
        grade["rate"][:, :, [1, 0], :].transpose(0, 2, 1, 3),
        atol=1e-13,
        rtol=0,
    )
    row = np.arange(120)
    sample = row * 256 // 120 * 32 + row % 32
    if len(np.unique(sample % 32)) != 32:
        raise AssertionError("Incomplete order coverage")
    models = (one, two)
    errors = np.stack([difference(r, public) for r in models])
    valid = [
        [
            audit(view(r, i), orders, pred[i, j], sample=sample)
            for j, r in enumerate(models)
        ]
        for i in range(3)
    ]
    detail = {k: np.stack([[m[k] for m in row] for row in valid]) for k in valid[0][0]}
    diagnostic = decompose(pred, grade["rows"], grade["target"], orders["test"])
    np.testing.assert_array_equal(
        diagnostic["correctBoth"], grade["counts"][:, :, :, 0, 0]
    )
    np.testing.assert_array_equal(
        diagnostic["fixed"] - diagnostic["harmed"],
        grade["counts"][:, :, :, 1, 0] - grade["counts"][:, :, :, 1, 4],
    )
    detail.update(diagnostic)
    return {
        "run": 8531,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8525, 8531)],
        "paths": data.PATHS,
        "models": data.MODELS,
        "layout": "R8524 checks with a leading input path. Rebuild contrast features by matching strings after lock. 120 native rows cover all 32 orders. Decisions cover raw improvement, incremental benefit and intrinsic advantage separately. Exploratory errors by path/model/seed: fixed or harmed by writing relative to gate extraction, outside candidate and disagreement counts, plus the five disjoint pair types. These do not change acceptance.",
    }, dict(
        detail,
        recount=recount,
        differenceError=errors,
        improved=np.array(grade["improved"].all()),
        additional=np.array(grade["additional"].all()),
        adopt=np.array(grade["internal"][2].all()),
    )


if __name__ == "__main__":
    data.io.save(data.file(8531, "verify"), *report())

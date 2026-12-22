"""R8187. Rebuild nearest transfers and verify interventions and paired effects."""

import numpy as np
import rtm_repair_memofollowblock_data as p
import rtm_repair_memofollowblock_en as en
import rtm_repair_memofollowblock_ko as ko
from rtm_repair_memofollow_replay import replay as solve_ridge
from rtm_repair_memofollow_replay import validate
from rtm_repair_memofollow_verify import direct_scores
from rtm_repair_memofollowblock_check import check
from rtm_repair_memofollowblock_features import replay

io, PINS = p.io, p.PINS
DEST = p.file(8187, "verify")


def verify_text(old, d):
    eq = np.testing.assert_array_equal
    for key in old.keys() - {"conditions"}:
        eq(old[key], d[key])
    eq(old["conditions"][:128], d["conditions"][:128])
    lookup = {
        text: (j, k)
        for j, fam in enumerate((*en.TEST, *ko.TEST))
        for k, text in enumerate(fam)
    }
    if len(lookup) != 128 or set(old["conditions"]) & set(lookup):
        raise ValueError("Repeated text")
    for row, key in enumerate(d["conditions"][128:], 128):
        eq(lookup[key], (d["group"][row], d["kind"][row]))


def report():
    old = io.load(p.old.DEST, PINS[8167])
    d = io.load(p.DEST, PINS[8182])
    y = io.load(p.file(8185, "policy"), PINS[8185])
    z = io.load(p.file(8186, "score"), PINS[8186])
    verify_text(old, d)
    t = validate(old)
    eq = np.testing.assert_array_equal
    for j, name in enumerate(p.MODELS):
        x = io.load(p.file(8183 + j, name), PINS[8183 + j])
        args = x["emb"], d["bits"], d["train"]
        coeff, nn = replay(*args, d["group"][:128])
        eq(nn, x["nearest"])
        eq(coeff, x["coeff"])
        np.testing.assert_allclose(x["ridge"], solve_ridge(*args), atol=1e-11, rtol=0)
        margins = direct_scores(d, x["emb"], coeff)
        np.testing.assert_allclose(
            margins, y["margins"][j, ..., 11:], rtol=0, atol=1e-11
        )
        eq(y["actions"][j, ..., 11:], margins > 1e-12)
        logits = x["logits"]
        eq(logits.argmax(-1), y["actions"][j, ..., :11])
        eq(np.diff(logits.astype(float), axis=-1)[..., 0], y["margins"][j, ..., :11])
        eq(y["restored"][j], (logits[:, :, 0] == logits[:, :, 7]).all())
        eq(y["general"][j], (x["generalMax"] == 0).all())
    return {
        "run": 8187,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8167, 8182, 8183, 8184, 8185, 8186)],
        "layout": "Recheck language assignment, earlier permissions, retrieval, direct scores, full action tables and strict success across services.",
    }, check(
        y["actions"],
        t,
        d["group"][128:],
        d["kind"][128:],
        y["restored"],
        y["general"],
        z,
    )


if __name__ == "__main__":
    io.save(DEST, *report())

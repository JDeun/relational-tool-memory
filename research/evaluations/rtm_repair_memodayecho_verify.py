"""R8503. Audit hidden reply sources, Bayesian controls, guarded memory and restoration."""

from functools import partial

import numpy as np
import rtm_repair_memodayecho_data as data
import rtm_repair_memodayveto_data as prior
from rtm_repair_memodayecho_post import verify
from rtm_repair_memodayecho_recount import recount
from rtm_repair_memodayecho_rule import check
from rtm_repair_memodayveto_verify import evaluate


def audit(data, public, extra, policy, truth, score):
    frozen = prior.read(8490)
    for key in ("weights", "fitCounts"):
        np.testing.assert_array_equal(public[key], frozen[key], strict=True)
    stale, changed = verify(public, extra, policy, truth, data.TEST)
    np.testing.assert_array_equal(score["stale"], stale, strict=True)
    np.testing.assert_array_equal(score["changed"], changed, strict=True)
    selected = public["selected"][0]
    recount(
        policy["choice"], truth["target"], truth["age"], selected, stale, changed, score
    )
    archived = np.take_along_axis(public["h"], public["sku"][:, None], axis=1)[:, 0]
    echo = selected & (extra[0] == archived)
    if (stale & ~echo).any():
        raise AssertionError("Stale receipt failed to match archival day")
    counts = np.array(
        [selected.sum(), stale.sum(), changed.sum(), echo.sum(), (echo & ~stale).sum()]
    )
    return partial(check, echo=echo), {"replyCounts": counts, "robust": score["robust"]}


def report():
    meta, arrays = evaluate(data, 8497, echo_audit=audit)
    meta["layout"] += (
        " Reply counts: queried, served from archive, stale with changed truth, observed equality, equality despite fresh reply. Recomputed all four restored decisions per internal reader."
    )
    return meta, arrays


if __name__ == "__main__":
    data.io.save(data.file(8503, "verify"), *report())

"""R1787. Same fit and inputs with a query-dependent past attention bias."""

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_trust_cause_slot_fit as original
import rtm_trust_cause_slot_query as query
import torch

reader, net, fit = original.reader, original.net, original.fit
PATH = reader.root / "rtm-autoresearch-1787-query.npz"
TIMES = reader.root / "rtm-autoresearch-1787-times.json"
OLD = "64510199cb114f2b37f61ff1d945d322df17167dbcc5002d21a9f2c0f8ab675c"


def odds_change(log_bias, count):
    # Query-to-query change in log attention ratios, maximized over heads and valid pairs.
    assert log_bias.shape == (2, len(count), 8, 7)
    delta = log_bias[0] - log_bias[1]
    valid = torch.arange(7, device=delta.device)[None, None, :] < count[:, None, None]
    hi = delta.masked_fill(~valid, -torch.inf).amax(-1)
    lo = delta.masked_fill(~valid, torch.inf).amin(-1)
    result = torch.where(count > 1, (hi - lo).amax(-1), 0.0)
    assert result.isfinite().all() and result.min() >= 0
    return result


def changes(rows, w, product):
    z = net.writes(rows.flatten(0, 1), w, "internal").reshape(2, -1, 8, 8)
    u = query.interact(z) if product else z
    return (
        odds_change(4 * u[..., :7].tanh(), rows[0, :, 72].long())
        .reshape(256, 64)
        .numpy()
    )


def prepare(path):
    assert reader.sha(original.PATH) == OLD
    with patch.object(net, "Reader", query.Reader):
        doc, times = original.prepare(path)
    _, _, _, rows = original.data.inputs()
    with np.load(original.PATH, allow_pickle=False) as f:
        for k in (
            "positions",
            "names",
            "extraNames",
            "trainMask",
            "heldMask",
            "order",
            "mass",
            "prompt",
            "ordinary",
            "ids",
        ):
            np.testing.assert_array_equal(f[k], doc[k])
        i = fit.net.KINDS.index("direct")
        for k in ("prob", "matrix", "losses"):
            np.testing.assert_array_equal(f[k][i], doc[k][i])
        j = fit.net.KINDS.index("internal")
        before = changes(rows, torch.from_numpy(f["matrix"][j]), False)
        after = changes(rows, torch.from_numpy(doc["matrix"][j]), True)
    assert before.max() == 0
    doc.update(previous=np.array(OLD), ratioChanges=np.stack([before, after]))
    return doc, times


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, times = prepare(Path(sys.argv[1]))
    fit.io.save(doc, times, PATH, TIMES, 1787)

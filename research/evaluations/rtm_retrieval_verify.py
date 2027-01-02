"""R5892. Replay the unseen transfer from the stored model reads and native operations."""

import json

import numpy as np
import rtm_identifier_verify as replay
import rtm_retrieval_score as final

plan = final.frozen
io = final.io
data = plan.data


def main():
    _, events, _, text = data.report()
    replay.compare(data.DEST, plan.OBS, events)
    replay.compare(data.TEXT, plan.SOURCE, text)
    for i in range(2):
        x, s = plan.load(i)
        assert len(x["tokens"]) == x["lengths"].sum()
        assert len(x["recordTokens"]) == x["recordLengths"].sum()
        assert x["keys"].shape == (56, len(x["value"]))
        assert len(set(x["recordIds"])) == 56
        links = plan.primary.pred.ridge.grouped(x["links"], data.prior.old.orders()[1])
        np.testing.assert_array_equal(links[:, 0], links[:, 1, ::-1])
        np.testing.assert_array_equal(np.unique(links), np.arange(56))
        assert s.shape == (112,)
        print(5888 + i, plan.locks.PINS[5888 + i])
    replay.compare(plan.DEST, plan.locks.PINS[5890], plan.report()[1])
    meta, raw = final.report()
    replay.compare(final.DEST, plan.locks.PINS[5891], raw)
    assert json.loads(final.DEST.read_text())["decisions"] == meta["decisions"]
    print("Verified six archives, the fitted reader and both adoption decisions.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()

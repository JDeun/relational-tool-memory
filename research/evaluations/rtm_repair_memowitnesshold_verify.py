"""R8007. Verify actual probe returns, hidden aliases and recheck scores."""

import numpy as np
import rtm_repair_memowitness_check as witness
from rtm_repair_apimemo_verify import _check


def _replay(runs, rows):
    """Execute each probe against both implementations, without using queries."""
    if len(rows) != 64 or runs.shape != (64, 3, 3):
        raise ValueError("Expected 64 tools with two probes each")
    returned = np.empty((64, 2, 2), dtype=np.int64)
    for t, (_, _, tools, first, second, _, expected) in enumerate(rows):
        if len(tools) != 2:
            raise ValueError("Expected two implementations per tool")
        for j, args in enumerate((first, second)):
            if repr(args) != runs[t, j, 0]:
                raise ValueError("Unexpected probe or input order")
            for version, fn in enumerate(tools):
                value = fn(*args)
                if (
                    type(value) is not int
                    or value != expected[2 * j + version]
                    or repr(value) != runs[t, j, 1 + version]
                ):
                    raise ValueError("Probe return disagrees with capture or fixture")
                returned[t, j, version] = value
    return returned


def _decisions(base, flip, returns):
    if base.shape != (2, 3, 64, 2, 2, 2, 18) or flip.shape != (
        *base.shape[:-1],
        2,
        3,
        18,
    ):
        raise ValueError("Expected 18 unchanged and refreshed methods")
    np.testing.assert_array_equal(base[..., 7], base[..., 0])
    for column in (7, 12):
        observed = flip[..., column]
        np.testing.assert_array_equal(
            observed, np.broadcast_to(base[..., column, None, None], observed.shape)
        )

    # Swapping an unobservable implementation label cannot change any
    # decision, even when the other (informative) record is rechecked.
    aliases = returns[..., 0] == returns[..., 1]
    for order, slot in np.ndindex(2, 2):
        mask = aliases[:, order ^ slot]
        old = base[:, :, mask, order]
        fresh = flip[:, :, mask, order]
        for votes in (old, fresh):
            np.testing.assert_array_equal(votes, np.flip(votes, axis=3 + slot))
        replayed = fresh[..., slot, :, :]
        np.testing.assert_array_equal(
            replayed, np.broadcast_to(old[..., None, :], replayed.shape)
        )


def verify(d, x, y):
    witness.verify(d["runs"], d["witness"])
    returns = d["runs"][:, :2, 1:].astype(np.int64)
    _decisions(x["base"], x["flip"], returns)
    result = {**witness.score(x["base"], x["flip"]), "returns": returns}
    _check({key: y[key] for key in result}, result)
    return result


def report(*, save=False):
    import rtm_repair_memowitnesshold_data as p
    from rtm_repair_memowitness_first import pairs as first
    from rtm_repair_memowitness_second import pairs as second

    sources = (8002, 8005, 8006)
    d = p.io.load(p.DEST, p.PINS[8002])
    x = p.io.load(p.file(8005, "policy"), p.PINS[8005])
    y = p.io.load(p.file(8006, "score"), p.PINS[8006])
    actual = _replay(d["runs"], (*first(), *second()))
    result = verify(d, x, y)
    np.testing.assert_array_equal(actual, result["returns"])
    meta = {
        "run": 8007,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in sources],
        "layout": "Replay the 256 probe returns and enumerate shared expressions independently. Check hidden aliases, retention, disabled reads and all 18 accuracy and disagreement tables.",
    }
    if save:
        p.io.save(p.file(8007, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)

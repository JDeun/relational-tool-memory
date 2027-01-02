"""Independent CPU replay of latent address groups and six trust policies."""

import numpy as np

eq = np.testing.assert_array_equal


def _array(data, key, shape, dtype):
    value = data[key]
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != dtype
    ):
        raise ValueError(f"Invalid {key} array")
    return value


def _group(history):
    # Multiplying the incident-centered matrix by 32 keeps the Gram matrix
    # exact in int64 and leaves its principal eigenspace unchanged.
    centered = 32 * history - history.sum(axis=1, keepdims=True)
    gram = centered.T @ centered
    values, vectors = np.linalg.eigh(gram.astype(np.float64))
    if np.isclose(values[-1], values[-2], rtol=1e-12, atol=1e-10):
        raise ValueError("Ambiguous leading incident direction")
    axis = vectors[:, -1]
    if axis[0] == 0:
        raise ValueError("Cannot orient the leading direction at address zero")
    return (axis > 0) == (axis[0] > 0)


def _rank(totals, tie):
    if len(set(tie)) != 32:
        raise ValueError("Repeated tie rank")
    total, last = totals
    old = np.where(total >= last, 1, -1)
    recent = np.where(last == 0, old, np.sign(last))

    def priority(a):
        return old[a] == recent[a], -abs(int(last[a])), int(tie[a])

    return old, recent, sorted(range(32), key=priority)[:8]


def _choices(history, group, old, recent, probe):
    # Only observed disagreements can provide evidence for a switch.
    eligible = (probe != 0) & (old != recent)
    favor = eligible & (probe == recent)
    oppose = eligible & (probe == old)
    votes = favor.astype(np.int64) - oppose
    switch = np.zeros((6, 6, 32), dtype=bool)
    switch[:, 0] = votes.sum(axis=1, keepdims=True) > 0
    for method, partition in ((1, np.arange(32) < 16), (2, group)):
        for members in (partition, ~partition):
            yes = favor[:, members].sum(axis=1, keepdims=True)
            no = oppose[:, members].sum(axis=1, keepdims=True)
            switch[:, method, members] = yes > no
            if method == 2:
                switch[:, 3, members] = (yes >= 2) & (no == 0)

    # Compute each incident's vote first, then distribute it back to addresses.
    # This uses uncentered signs. The sixth method keeps the prior everywhere.
    switch[:, 4] = (votes @ history.T) @ history > 0
    decisions = np.where(switch, recent, old)
    return np.where(probe[:, None] != 0, probe[:, None], decisions)


def check(bank, live, policy):
    """Verify selection before using the eight verified signs in each world."""
    episodes = _array(bank, "episodes", (128, 32, 32), np.int8)
    totals = _array(bank, "totals", (128, 2, 32), np.int64)
    tie = _array(bank, "tie", (128, 32), np.int64)
    truth = _array(bank, "truth", (128, 6, 32), np.int8)
    order = _array(live, "order", (128, 8), np.int64)
    probe = _array(live, "probe", (128, 6, 32), np.int8)
    group = _array(policy, "group", (128, 32), np.bool_)
    sign = _array(policy, "sign", (128, 6, 6, 32), np.int8)
    if not np.isin(episodes, (-1, 1)).all() or not np.isin(truth, (-1, 1)).all():
        raise ValueError("Expected signed incident and current directions")
    for i in range(128):
        history = episodes[i].astype(np.int64)
        inferred = _group(history)
        eq(group[i], inferred, err_msg=f"Group mismatch in stream {i}")
        old, recent, addresses = _rank(totals[i], tie[i])
        eq(order[i], addresses, err_msg=f"Probe order mismatch in stream {i}")
        observed = np.zeros((6, 32), np.int8)
        observed[:, addresses] = truth[i][:, addresses]
        eq(probe[i], observed, err_msg=f"Incorrect probe replies in stream {i}")
        expected = _choices(history, inferred, old, recent, probe[i])
        eq(sign[i], expected, err_msg=f"History choice mismatch in stream {i}")

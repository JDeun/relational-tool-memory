"""Synthetic tests for exact all-history and recent counts under corrections."""

import unittest

import numpy as np
from rtm_repair_memodayscalelog_store import Store

eq = np.testing.assert_array_equal
INVALID = (ValueError, TypeError, IndexError)


def sample(n=13):
    rng = np.random.default_rng(103)
    route = rng.permutation(np.arange(100, 164, dtype=np.int32)).reshape(32, 2)
    reverse = rng.integers(2, size=(n, 32, 1), dtype=np.int8)
    keys = np.where(reverse, route[:, ::-1], route)
    actions = rng.integers(2, size=(n, 32, 1), dtype=np.int8) ^ np.array(
        [0, 1], np.int8
    )
    # Include large positive and negative sums, independent of physical key order.
    actions[:, 0] = keys[:, 0] == route[0, 1]
    actions[:, 1] = keys[:, 1] == route[1, 0]
    return route, keys, actions


def expected(route, keys, actions):
    result = np.zeros((2, 32), np.int64)
    for i, a in np.ndindex(actions.shape[:2]):
        mapping = dict(zip(keys[i, a], actions[i, a], strict=True))
        left, right = route[a]
        delta = int(mapping[right]) - int(mapping[left])
        result[0, a] += delta
        if i >= len(actions) - 8:
            result[1, a] += delta
    return result


class ScaleLogStore(unittest.TestCase):
    def test_join_order_width_and_storage(self):
        for n in (8, 9, 257):
            inputs = sample(n)
            want = expected(*inputs)
            eq(want[:, :2], [[n, -n], [8, -8]])
            for incremental in (False, True):
                with self.subTest(n=n, incremental=incremental):
                    store = Store(*inputs, incremental)
                    result = store.totals()
                    self.assertEqual(result.dtype, np.int64)
                    eq(result, want)
                    raw_bytes = sum(x.nbytes for x in inputs)
                    self.assertEqual(
                        store.storage(), raw_bytes + incremental * want.nbytes
                    )

    def test_window_boundaries_repeated_addresses_and_exact_restore(self):
        route, keys, actions = sample()
        stores = [Store(route, keys, actions, mode) for mode in (False, True)]
        snapshots = [store.totals() for store in stores]
        initial = expected(route, keys, actions)
        # Rows 4 and 5 straddle the window. Rows 5 and 12 are its endpoints.
        rows = np.array([12, 4, 5, 0, 5], np.int32)
        addresses = np.array([0, 0, 0, 1, 31], np.int64)
        original = actions[rows, addresses]
        for replacements in (1 - original, 1 - original, original):
            actions[rows, addresses] = replacements
            want = expected(route, keys, actions)
            if not np.array_equal(replacements, original):
                eq((want - initial)[:, :2], [[-6, 2], [-4, 0]])
            for store, snapshot in zip(stores, snapshots, strict=True):
                store.update(rows, addresses, replacements)
                eq(store.totals(), want)
                eq(snapshot, initial)
        eq(want, initial)

    def test_caller_mutation_cannot_change_stored_records(self):
        for incremental in (False, True):
            route, keys, actions = sample()
            store = Store(route, keys, actions, incremental)
            rows, addresses = np.array([0, 12]), np.array([7, 2])
            values = 1 - actions[rows, addresses]
            want = expected(route, keys, actions)
            route.fill(0)
            keys.fill(0)
            actions.fill(0)
            eq(store.totals(), want)
            store.update(rows, addresses, values)
            values.fill(0)
            route, keys, actions = sample()
            actions[rows, addresses] ^= 1
            eq(store.totals(), expected(route, keys, actions))

    def test_invalid_history_is_rejected_before_use(self):
        route, keys, actions = sample()
        duplicate = route.copy()
        duplicate[0, 0] = duplicate[0, 1]
        foreign = keys.copy()
        foreign[-1, -1] = route[0]
        repeated = keys.copy()
        repeated[-1, -1, 0] = repeated[-1, -1, 1]
        for inputs in (
            sample(7),
            (route[:-1], keys, actions),
            (route, keys[:-1], actions),
            (route, keys, actions[..., 0]),
            (route.astype(np.int64), keys, actions),
            (route, keys.astype(np.int64), actions),
            (route, keys, actions.astype(np.int32)),
            (duplicate, keys, actions),
            (route, foreign, actions),
            (route, repeated, actions),
            (route, keys, np.zeros_like(actions)),
            (route, keys, 3 * actions - 1),
        ):
            for mode in (False, True):
                with self.assertRaises(INVALID):
                    Store(*inputs, mode)

    def test_invalid_batch_cannot_apply_a_valid_prefix(self):
        inputs = sample()
        rows, addresses = np.array([5, 8]), np.array([0, 3])
        values = 1 - inputs[2][rows, addresses]
        before = expected(*inputs)
        bad_batches = (
            (np.array([5, -1]), addresses, values),
            (np.array([5, 13]), addresses, values),
            (rows, np.array([0, -1]), values),
            (rows, np.array([0, 32]), values),
            (rows.astype(float), addresses, values),
            (rows, addresses.astype(bool), values),
            (rows[:1], addresses, values),
            (rows, addresses, values[:1]),
            (np.array([5, 5]), np.array([0, 0]), values),
            (rows, addresses, values.astype(np.int32)),
            (rows, addresses, np.array([values[0], [1, 1]], np.int8)),
            (rows, addresses, np.array([values[0], [-1, 2]], np.int8)),
        )
        for mode in (False, True):
            for case, batch in enumerate(bad_batches):
                with self.subTest(incremental=mode, case=case):
                    store = Store(*inputs, mode)
                    with self.assertRaises(INVALID):
                        store.update(*batch)
                    eq(store.totals(), before)
                    # A later valid update must also see the original actions.
                    store.update(rows, addresses, values)
                    after = inputs[2].copy()
                    after[rows, addresses] = values
                    eq(store.totals(), expected(inputs[0], inputs[1], after))

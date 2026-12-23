"""Synthetic, CPU-only replay of grouped SQL routing against the batched paths."""

import unittest
from unittest.mock import patch

import numpy as np
import rtm_repair_memodaymigration_policy as batch
import rtm_repair_memodayservice_route as route
import torch
from rtm_repair_memodayalignment_layer import Memory, Router, make_state
from rtm_repair_memodaymigration_sql import Service
from rtm_repair_memodaymigration_tree import plan

eq = np.testing.assert_array_equal


class ServiceRouteTest(unittest.TestCase):
    def test_local_history_prior_adaptive_actions_and_posterior(self):
        rng = np.random.default_rng(471)
        for regime in range(3):
            errors = rng.permutation([True] * 6 + [False] * 18).reshape(8, 3)
            with Service(120 + regime, regime) as db:
                history, changed = db.history()
                mixed = batch.priors(history, changed)[0][0]
                _, tree = plan(mixed, "free")
                actions, replies = batch.observe(
                    db, np.broadcast_to(tree, (7, 8, 7)), errors
                )
                observed = replies[0, ..., 1] == replies[0, ..., 2]
                expected = batch.posterior(mixed, actions[0], observed)
                for g in range(8):
                    obs = route.observe(db, np.int64(g), errors[g])
                    span = slice(8 * g, 8 * g + 8)
                    eq(obs[0], history[span])
                    eq(obs[1], changed[span])
                    eq(obs[2], mixed[g])
                    eq(obs[3], actions[0, g])
                    eq(obs[4], replies[0, g])
                    prob = route.predict(obs, "analytic")
                    self.assertEqual(prob.dtype, np.float64)
                    np.testing.assert_allclose(
                        prob, expected[g], rtol=1e-13, atol=1e-14
                    )

    def test_history_select_and_three_local_calls(self):
        with Service(118, 1) as db:
            statements = []
            db._connection().set_trace_callback(statements.append)
            # Force all three probes to the same address to exercise retry steps.
            with patch.object(route, "plan", return_value=(0, np.full(7, 4))):
                obs = route.observe(db, 5, np.array([False, True, False]))
        eq(obs[3], [4, 4, 4])
        self.assertEqual(len(statements), 4)
        self.assertIn("policy >= 40 AND policy < 48", statements[0])
        attempts = [0] * 8
        for a, query in zip(obs[3], statements[1:], strict=True):
            self.assertIn(f"policy = {40 + a} AND step = {2 + attempts[a]}", query)
            attempts[a] += 1

    def test_router_cpu_off_aligned_and_external(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(304)
            router = Router(Memory().eval(), 0.375)
        with Service(19, 1) as db:
            obs = [
                route.observe(db, g, np.array([False, g % 2 == 0, True]))
                for g in range(8)
            ]
        states = np.stack([make_state(h, c, a, r) for h, c, _, a, r in obs])
        for mode in ("off", "aligned", "external"):
            router.write(states)
            z = (
                router("aligned" if mode == "external" else mode)
                .numpy()
                .astype(np.float64)
            )
            expected = 1 / (1 + np.exp(-z))
            values = np.stack([route.predict(o, mode, router) for o in obs])
            self.assertEqual(values.dtype, np.float64)
            np.testing.assert_allclose(values, expected, atol=1e-7, rtol=0)
            eq(router.state.numpy(), states[-1])
        eq(
            route.predict(obs[0], "aligned", router),
            route.predict(obs[0], "external", router),
        )

    def test_invalid_inputs(self):
        with Service(18, 0) as db:
            errors = np.zeros(3, dtype=bool)
            for g in (-1, 8, False):
                with self.assertRaises((TypeError, ValueError)):
                    route.observe(db, g, errors)
            for bad in (errors[:2], errors.astype(np.int64)):
                with self.assertRaises(ValueError):
                    route.observe(db, 0, bad)
            obs = route.observe(db, 0, errors)
            for mode in ("bad", "aligned", "external", "off"):
                with self.assertRaises(ValueError):
                    route.predict(obs, mode)
        with self.assertRaises(RuntimeError):
            route.observe(db, 0, errors)

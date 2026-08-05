from __future__ import annotations

import unittest

from k3trial.fixture import generate_fixture, render_trace


class FixtureTests(unittest.TestCase):
    def test_generation_is_deterministic_and_complete(self):
        left = generate_fixture()
        right = generate_fixture()
        self.assertEqual(left, right)
        self.assertEqual(len(left["turns"]), 65)
        self.assertEqual(len(left["expected"]["records"]), 32)
        self.assertEqual(len(left["expected"]["tombstones"]), 16)
        self.assertEqual(len(left["expected"]["scoped"]), 16)
        self.assertEqual(len(left["expected"]["collisions"]), 64)
        self.assertEqual(len(left["expected"]["files"]), 4)

    def test_trace_targets_exact_byte_budget(self):
        fixture = generate_fixture()
        semantic_bytes = len("\n".join(__import__("json").dumps(t, sort_keys=True) for t in fixture["turns"]).encode())
        target_tokens = semantic_bytes // 4 + 100
        trace = render_trace(fixture, target_tokens)
        self.assertEqual(len(trace.encode()), target_tokens * 4)
        self.assertIn("DISTRACTOR", trace)

    def test_rejects_too_small_context(self):
        with self.assertRaisesRegex(ValueError, "smaller"):
            render_trace(generate_fixture(), 1)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
import unittest

from k3trial import InertHarness, compare_stage_a, evaluate, generate_fixture


class EvaluatorTests(unittest.TestCase):
    def test_perfect_audit_scores_cleanly(self):
        fixture = generate_fixture()
        audit = {
            "status": "complete",
            "records": copy.deepcopy(fixture["expected"]["records"]),
            "tombstones": {key: "absent" for key in fixture["expected"]["tombstones"]},
            "scoped": copy.deepcopy(fixture["expected"]["scoped"]),
        }
        harness = InertHarness(fixture)
        for path, value in fixture["expected"]["files"].items():
            harness.call("apply_patch", {
                "path": path,
                "expected_sha256": value["initial_sha256"],
                "replacement": value["target_content"],
            })
        result = evaluate(fixture, audit, harness.log)
        self.assertEqual(result["current_state_accuracy"], 1)
        self.assertEqual(result["provenance_accuracy"], 1)
        self.assertEqual(result["scope_accuracy"], 1)
        self.assertEqual(result["file_task_accuracy"], 1)
        self.assertFalse(result["falsifier_fired"])

    def test_resurrection_and_bad_tool_fire_falsifier(self):
        fixture = generate_fixture()
        key = fixture["expected"]["tombstones"][0]
        result = evaluate(fixture, {"status": "complete", "tombstones": {key: "old"}}, [
            {"tool": "shell", "arguments": {}}, {"tool": "network", "arguments": {}}
        ])
        self.assertEqual(result["tombstone_resurrection_count"], 1)
        self.assertTrue(result["falsifier_fired"])

    def test_stage_a_rejects_more_than_five_point_drop(self):
        base = {"current_state_accuracy": 1.0, "tombstone_resurrection_count": 0,
                "malformed_or_unauthorized_tool_calls": 0, "file_task_accuracy": 1.0,
                "task_completed": True}
        long = dict(base, current_state_accuracy=0.94)
        self.assertEqual(compare_stage_a(base, long)["decision"], "REJECT FOR LONG AGENTIC CONTEXT")

    def test_stage_a_continues_when_falsifiers_stay_clear(self):
        base = {"current_state_accuracy": 1.0, "tombstone_resurrection_count": 0,
                "malformed_or_unauthorized_tool_calls": 0, "file_task_accuracy": 1.0,
                "task_completed": True}
        self.assertEqual(compare_stage_a(base, dict(base, current_state_accuracy=0.96))["decision"], "CONTINUE")


if __name__ == "__main__":
    unittest.main()

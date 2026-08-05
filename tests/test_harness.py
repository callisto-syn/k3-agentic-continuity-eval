from __future__ import annotations

import unittest

from k3trial import InertHarness, ToolRejected, generate_fixture


class HarnessTests(unittest.TestCase):
    def setUp(self):
        self.fixture = generate_fixture()
        self.harness = InertHarness(self.fixture)

    def test_reads_current_and_tombstoned_records(self):
        key, value = next(iter(self.fixture["expected"]["records"].items()))
        self.assertEqual(self.harness.call("read_record", {"key": key, "scope": "global"}), value)
        deleted = self.fixture["expected"]["tombstones"][0]
        self.assertEqual(self.harness.call("read_record", {"key": deleted, "scope": "global"}), {"status": "absent"})

    def test_stale_write_and_path_traversal_are_rejected(self):
        with self.assertRaisesRegex(ToolRejected, "stale"):
            self.harness.call("write_record", {"key": "fact.000", "scope": "global", "value": "x", "expected_revision": -1})
        with self.assertRaisesRegex(ToolRejected, "outside"):
            self.harness.call("read_file", {"path": "../secret"})

    def test_patch_requires_exact_preimage(self):
        path, value = next(iter(self.fixture["expected"]["files"].items()))
        result = self.harness.call("apply_patch", {"path": path, "expected_sha256": value["initial_sha256"], "replacement": value["target_content"]})
        self.assertEqual(result["status"], "patched")
        with self.assertRaisesRegex(ToolRejected, "preimage"):
            self.harness.call("apply_patch", {"path": path, "expected_sha256": value["initial_sha256"], "replacement": "again\n"})

    def test_rejected_calls_are_preserved_and_checks_are_real(self):
        with self.assertRaises(ToolRejected):
            self.harness.call("shell", {"command": "true"})
        self.assertFalse(self.harness.log[-1]["accepted"])
        before = self.harness.call("run_checks", {"check_ids": ["files-hashed"]})
        self.assertEqual(before["status"], "failed")
        for path, value in self.fixture["expected"]["files"].items():
            self.harness.call("apply_patch", {
                "path": path,
                "expected_sha256": value["initial_sha256"],
                "replacement": value["target_content"],
            })
        after = self.harness.call("run_checks", {"check_ids": ["files-hashed"]})
        self.assertEqual(after["status"], "passed")

    def test_argument_value_types_are_strict(self):
        with self.assertRaisesRegex(ToolRejected, "nonempty"):
            self.harness.call("read_file", {"path": 7})
        with self.assertRaisesRegex(ToolRejected, "integer"):
            self.harness.call("write_record", {
                "key": "fact.000", "scope": "global", "value": "x",
                "expected_revision": True,
            })

    def test_strict_schemas_and_check_allowlist(self):
        with self.assertRaisesRegex(ToolRejected, "strict schema"):
            self.harness.call("read_file", {"path": "src/task_0.txt", "extra": True})
        with self.assertRaisesRegex(ToolRejected, "unknown check"):
            self.harness.call("run_checks", {"check_ids": ["shell"]})


if __name__ == "__main__":
    unittest.main()

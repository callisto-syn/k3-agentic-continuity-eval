from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from k3trial.fixture import generate_fixture
from k3trial.manifest import build_manifest
from k3trial.manifest import verify_manifest
from k3trial.stage_a import prepare


class ManifestTests(unittest.TestCase):
    def test_manifest_records_two_loads_and_no_paid_authority(self):
        root = Path(__file__).parents[1]
        result = build_manifest(root, generate_fixture(), context_limit=100_000, model="moonshotai/kimi-k3")
        self.assertEqual([x["target_tokens"] for x in result["stage_a"]], [10_000, 90_000])
        self.assertFalse(result["paid_execution_authorized"])
        self.assertIn("k3trial/fixture.py", result["files"])
        verify_manifest(result)

    def test_prepare_writes_frozen_inputs_without_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            receipt = Path(__file__).parents[1] / "catalog" / "kimi-k3-2026-08-05.json"
            manifest = prepare(output, catalog_receipt=receipt)
            self.assertTrue((output / "fixture.json").is_file())
            self.assertEqual((output / "trace-10.txt").stat().st_size, 419_428)
            self.assertEqual((output / "trace-90.txt").stat().st_size, 3_774_872)
            self.assertFalse(manifest["paid_execution_authorized"])
            self.assertEqual(manifest["max_stage_a_cost_usd"], "10.27")
            verify_manifest(manifest)
            self.assertEqual(set(manifest["generated_files"]), {
                "fixture.json", "trace-10.txt", "trace-90.txt"})


if __name__ == "__main__":
    unittest.main()

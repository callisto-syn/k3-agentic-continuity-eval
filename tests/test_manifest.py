from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from k3trial.fixture import generate_fixture
from k3trial.manifest import build_manifest, file_sha256
from k3trial.manifest import verify_manifest
from k3trial.stage_a import prepare
from k3trial.run_nous_stage_a import verify_frozen_inputs


class ManifestTests(unittest.TestCase):
    def test_live_calibrated_artifact_is_the_safely_sized_frozen_set(self):
        root = Path(__file__).parents[1]
        frozen = root / "artifacts" / "stage-a-chat-calibrated"
        manifest = __import__("json").loads((frozen / "manifest.json").read_text())
        verify_manifest(manifest)
        self.assertEqual(
            [x["exact_trace_bytes"] for x in manifest["stage_a"]],
            [209_714, 1_887_436],
        )
        self.assertEqual(manifest["trace_sizing"]["bytes_per_target_token"], 2)
        for name, digest in manifest["generated_files"].items():
            self.assertEqual(file_sha256(frozen / name), digest)
        for name in (
            "k3trial/chat_transport.py",
            "k3trial/evaluator.py",
            "k3trial/nous_transport.py",
            "k3trial/run_nous_stage_a.py",
            "k3trial/stage_a_runner.py",
        ):
            self.assertEqual(file_sha256(root / name), manifest["files"][name])

    def test_live_calibrated_artifact_rejects_superseded_authorization(self):
        root = Path(__file__).parents[1]
        with self.assertRaisesRegex(ValueError, "authorization receipt is invalid"):
            verify_frozen_inputs(
                root / "artifacts" / "stage-a-chat-calibrated",
                root / "catalog" / "kimi-k3-2026-08-05.json",
            )

    def test_manifest_records_two_loads_and_no_paid_authority(self):
        root = Path(__file__).parents[1]
        result = build_manifest(root, generate_fixture(), context_limit=100_000, model="moonshotai/kimi-k3")
        self.assertEqual([x["target_tokens"] for x in result["stage_a"]], [10_000, 90_000])
        self.assertEqual(result["trace_sizing"]["bytes_per_target_token"], 2)
        self.assertEqual(result["trace_sizing"]["limitation"], "estimate_not_provider_tokenizer")
        self.assertFalse(result["paid_execution_authorized"])
        self.assertIn("k3trial/fixture.py", result["files"])
        verify_manifest(result)

    def test_prepare_writes_frozen_inputs_without_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / "run"
            receipt = Path(__file__).parents[1] / "catalog" / "kimi-k3-2026-08-05.json"
            manifest = prepare(output, catalog_receipt=receipt)
            self.assertTrue((output / "fixture.json").is_file())
            self.assertEqual((output / "trace-10.txt").stat().st_size, 209_714)
            self.assertEqual((output / "trace-90.txt").stat().st_size, 1_887_436)
            self.assertFalse(manifest["paid_execution_authorized"])
            self.assertEqual(manifest["max_stage_a_cost_usd"], "10.27")
            self.assertEqual(
                [x["exact_trace_bytes"] for x in manifest["stage_a"]],
                [209_714, 1_887_436],
            )
            verify_manifest(manifest)
            self.assertEqual(set(manifest["generated_files"]), {
                "fixture.json", "trace-10.txt", "trace-90.txt"})


if __name__ == "__main__":
    unittest.main()

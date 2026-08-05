from __future__ import annotations

from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import unittest

from k3trial import TrialNormalizer, build_fresh_green_receipt
from test_normalizer import stream


ROOT = Path(__file__).parents[1]


def load_frozen_contract():
    path = ROOT / "contract" / "contract.py"
    spec = importlib.util.spec_from_file_location("syne_frozen_contract", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ReceiptIntegrationTests(unittest.TestCase):
    def make_receipt(self):
        normalizer = TrialNormalizer()
        for event in stream():
            normalizer.consume(event)
        return build_fresh_green_receipt(
            normalizer.public_evidence(),
            run_id="fresh-control-integration",
            thread_id="synthetic-thread",
            nonce="nonce-123",
            started_at=datetime(2026, 8, 5, 0, 0, tzinfo=timezone.utc),
            finished_at=datetime(2026, 8, 5, 0, 1, tzinfo=timezone.utc),
        )

    def test_normalized_evidence_builds_contract_valid_receipt(self):
        load_frozen_contract().validate_run(self.make_receipt())

    def test_receipt_contains_no_raw_identifiers_or_nonce(self):
        rendered = repr(self.make_receipt())
        self.assertNotIn("synthetic-thread", rendered)
        self.assertNotIn("nonce-123", rendered)
        self.assertNotIn("resp-1", rendered)


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import copy
from decimal import Decimal
import json
from pathlib import Path
import unittest

from k3trial.cost import compute_stage_a_maximum, validate_stage_a_bound


ROOT = Path(__file__).parents[1]


class CostTests(unittest.TestCase):
    def receipt(self):
        return json.loads((ROOT / "catalog" / "kimi-k3-2026-08-05.json").read_text())

    def test_bound_is_exact_and_conservatively_rounded(self):
        receipt = self.receipt()
        self.assertEqual(compute_stage_a_maximum(receipt), Decimal("10.2629376"))
        validate_stage_a_bound(receipt)

    def test_underdeclared_bound_fails(self):
        receipt = copy.deepcopy(self.receipt())
        receipt["stage_a_bound"]["maximum_usd"] = "10.26"
        with self.assertRaisesRegex(ValueError, "does not cover"):
            validate_stage_a_bound(receipt)

    def test_retries_fail(self):
        receipt = copy.deepcopy(self.receipt())
        receipt["stage_a_bound"]["retry_count"] = 1
        with self.assertRaisesRegex(ValueError, "no retries"):
            validate_stage_a_bound(receipt)

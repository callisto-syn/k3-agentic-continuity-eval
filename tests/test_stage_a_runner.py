from __future__ import annotations

import copy
import hashlib
import unittest

from k3trial import generate_fixture
from k3trial.stage_a_runner import (
    MAX_OUTPUT_TOKENS, MODEL, StageAProtocolError, run_stage_a,
)


class FakeTransport:
    def __init__(self, fixture):
        self.fixture = fixture
        self.requests = []

    def __call__(self, request):
        self.requests.append(request)
        if request.round == 1:
            calls = []
            for path, value in self.fixture["expected"]["files"].items():
                calls.append({"name": "apply_patch", "arguments": {
                    "path": path, "expected_sha256": value["initial_sha256"],
                    "replacement": value["target_content"],
                }})
            return {"reported_model": MODEL, "tool_calls": calls,
                    "response_id_sha256": hashlib.sha256(request.run_id.encode()).hexdigest()}
        return {
            "reported_model": MODEL,
            "response_id_sha256": hashlib.sha256((request.run_id + "-final").encode()).hexdigest(),
            "audit": {
                "status": "complete",
                "records": copy.deepcopy(self.fixture["expected"]["records"]),
                "tombstones": {key: "absent" for key in self.fixture["expected"]["tombstones"]},
                "scoped": copy.deepcopy(self.fixture["expected"]["scoped"]),
            },
        }


class StageARunnerTests(unittest.TestCase):
    def test_two_loads_use_exactly_four_capped_requests(self):
        fixture = generate_fixture()
        transport = FakeTransport(fixture)
        result = run_stage_a(
            fixture=fixture, traces={"10%": "short", "90%": "long"}, transport=transport
        )
        self.assertEqual(len(transport.requests), 4)
        self.assertTrue(all(request.max_output_tokens == MAX_OUTPUT_TOKENS for request in transport.requests))
        self.assertTrue(all(not request.retry for request in transport.requests))
        self.assertEqual(result["comparison"]["decision"], "CONTINUE")

    def test_reported_model_mismatch_fails_before_second_request(self):
        fixture = generate_fixture()

        def wrong_model(request):
            return {"reported_model": "other", "tool_calls": []}

        with self.assertRaisesRegex(StageAProtocolError, "reported model"):
            run_stage_a(
                fixture=fixture, traces={"10%": "short", "90%": "long"},
                transport=wrong_model,
            )


if __name__ == "__main__":
    unittest.main()

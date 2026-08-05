import io
import json
import unittest
from decimal import Decimal
from unittest.mock import patch

from k3trial.nous_transport import NousTransport, exact_cost_usd, validate_spend_preflight
from k3trial.stage_a_runner import StageAProtocolError, StageARequest


class Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *_): return None


class NousTransportTests(unittest.TestCase):
    def test_spend_preflight_and_exact_cost(self):
        catalog = {
            "stage_a_bound": {
                "request_count_max": 4, "retry_count": 0,
                "output_tokens_per_request_max": 4096,
                "maximum_usd": "10.27", "calculation_usd": "10.2629376",
            },
            "pricing": {
                "input_usd_per_million_tokens": "2.40",
                "output_usd_per_million_tokens": "12.00",
            },
        }
        validate_spend_preflight(catalog, Decimal("10.27"))
        receipts = [{"usage": {"input_tokens": 1000, "output_tokens": 100}}]
        self.assertEqual(exact_cost_usd(receipts, catalog), "0.0036000")
        with self.assertRaises(StageAProtocolError):
            validate_spend_preflight(catalog, Decimal("10.26"))

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_translates_two_rounds_without_persisting_payload(self, _token):
        replies = iter([
            {"id": "r1", "model": "moonshotai/kimi-k3", "output": [
                {"type": "function_call", "call_id": "call-1", "name": "apply_patch", "arguments": '{"path":"a","expected_sha256":"b","replacement":"c"}'}]},
            {"id": "r2", "model": "moonshotai/kimi-k3", "output": [
                {"type": "message", "content": [{"type": "output_text", "text": '{"status":"complete","records":{},"tombstones":{},"scoped":{}}'}]}]},
        ])
        sent = []
        def opener(req, timeout):
            sent.append(json.loads(req.data))
            self.assertEqual(req.get_header("Authorization"), "Bearer secret")
            return Response(json.dumps(next(replies)).encode())
        transport = NousTransport(opener=opener)
        first = transport(StageARequest("run", 1, "moonshotai/kimi-k3", {"trace": "TRACE", "instruction": {}}))
        result = {"index": 0, "ok": True, "result": {"status": "patched"}}
        second = transport(StageARequest("run", 2, "moonshotai/kimi-k3", {"tool_results": [result], "prior_response_id": "ignored"}))
        self.assertEqual(first["tool_calls"][0]["name"], "apply_patch")
        self.assertEqual(second["audit"]["status"], "complete")
        self.assertEqual(sent[1]["previous_response_id"], "r1")
        self.assertEqual(sent[1]["input"][0]["call_id"], "call-1")
        self.assertEqual(json.loads(sent[1]["input"][0]["output"]), result)
        self.assertTrue(sent[0]["parallel_tool_calls"])
        self.assertNotIn("TRACE", json.dumps(transport.receipts))

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_fifth_call_is_rejected_before_network(self, _token):
        def opener(req, timeout):
            return Response(json.dumps({"id": "r", "model": "moonshotai/kimi-k3", "output": []}).encode())
        transport = NousTransport(opener=opener)
        for i in range(4):
            transport(StageARequest(f"run{i}", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        with self.assertRaises(StageAProtocolError):
            transport(StageARequest("overflow", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))


if __name__ == "__main__":
    unittest.main()

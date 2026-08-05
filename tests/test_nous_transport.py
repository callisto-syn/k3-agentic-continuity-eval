import io
import json
import tempfile
import threading
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

from k3trial.nous_transport import (
    PersistentRunLedger, NousTransport, ProviderResponseInvalid,
    ProviderStreamIncomplete, ProviderTerminalFailure, exact_cost_usd,
    validate_postflight, validate_spend_preflight,
)
from k3trial.stage_a_runner import StageAProtocolError, StageARequest
from k3trial.stage_a_runner import run_stage_a


class Response(io.BytesIO):
    def __enter__(self): return self
    def __exit__(self, *_): return None


class NousTransportTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.ledger_path = Path(self.tempdir.name) / "ledger.json"

    def tearDown(self):
        self.tempdir.cleanup()

    def transport(self, opener):
        return NousTransport(opener=opener, ledger=PersistentRunLedger(self.ledger_path))

    def test_spend_preflight_and_exact_cost(self):
        catalog = {
            "requested_model": "moonshotai/kimi-k3",
            "stage_a_bound": {
                "run_count": 2, "requests_per_run_max": 2,
                "request_count_max": 4, "retry_count": 0,
                "input_tokens_per_request_max": 1_048_576,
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
            {"id": "r1", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 1, "output_tokens": 1}, "output": [
                {"type": "function_call", "call_id": "call-1", "name": "apply_patch", "arguments": '{"path":"a","expected_sha256":"b","replacement":"c"}'}]},
            {"id": "r2", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 1, "output_tokens": 1}, "output": [
                {"type": "message", "content": [{"type": "output_text", "text": '{"status":"complete","records":{},"tombstones":{},"scoped":{}}'}]}]},
        ])
        sent = []
        def opener(req, timeout):
            sent.append(json.loads(req.data))
            self.assertEqual(req.get_header("Authorization"), "Bearer secret")
            self.assertEqual(req.get_header("User-agent"), "Hermes-Agent/1.0")
            self.assertEqual(req.get_header("Accept"), "application/json")
            return Response(json.dumps(next(replies)).encode())
        transport = self.transport(opener)
        first = transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "TRACE", "instruction": {}}))
        result = {"index": 0, "ok": True, "result": {"status": "patched"}}
        second = transport(StageARequest("stage-a-10", 2, "moonshotai/kimi-k3", {"tool_results": [result], "prior_response_id": "ignored"}))
        self.assertEqual(first["tool_calls"][0]["name"], "apply_patch")
        self.assertEqual(second["audit"]["status"], "complete")
        self.assertEqual(sent[1]["previous_response_id"], "r1")
        self.assertEqual(sent[0]["model"], "moonshotai/kimi-k3")
        self.assertEqual(sent[1]["model"], "moonshotai/kimi-k3")
        self.assertEqual(sent[0]["max_output_tokens"], 4096)
        self.assertEqual(sent[1]["max_output_tokens"], 4096)
        self.assertTrue(sent[0]["stream"])
        self.assertTrue(sent[1]["stream"])
        self.assertEqual(sent[1]["input"][0]["call_id"], "call-1")
        self.assertEqual(json.loads(sent[1]["input"][0]["output"]), result)
        self.assertTrue(sent[0]["parallel_tool_calls"])
        self.assertNotIn("TRACE", json.dumps(transport.receipts))

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_parses_terminal_sse_response(self, _token):
        response = {
            "id": "stream-1", "model": "moonshotai/kimi-k3",
            "usage": {"input_tokens": 10, "output_tokens": 2},
            "output": [{
                "type": "function_call", "call_id": "call-1", "name": "run_checks",
                "arguments": '{"check_ids":["records-current"]}',
            }],
        }
        body = (
            b"event: response.created\n"
            b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"stream-1\"}}\n\n"
            + b"event: response.completed\n"
            + b"data: " + json.dumps({"type": "response.completed", "response": response}).encode() + b"\n\n"
            + b"data: [DONE]\n\n"
        )
        result = self.transport(lambda _req, timeout: Response(body))(
            StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}})
        )
        self.assertEqual(result["tool_calls"][0]["name"], "run_checks")

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_sse_without_completion_is_indeterminate(self, _token):
        body = b"data: {\"type\":\"response.created\",\"response\":{\"id\":\"stream-1\"}}\n\ndata: [DONE]\n\n"
        transport = self.transport(lambda _req, timeout: Response(body))
        with self.assertRaises(StageAProtocolError):
            transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(transport.ledger.snapshot()["requests"][0]["status"], "indeterminate")

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_sse_terminal_and_malformed_outcomes_are_distinct(self, _token):
        cases = [
            (b'data: {"type":"response.failed"}\n\n', ProviderTerminalFailure, "provider_failed"),
            (b'data: {"type":"response.incomplete"}\n\n', ProviderTerminalFailure, "provider_incomplete"),
            (b'data: {"type":"error"}\n\n', ProviderTerminalFailure, "provider_failed"),
            (b'data: not-json\n\n', ProviderResponseInvalid, "response_invalid"),
            (b'data: []\n\n', ProviderResponseInvalid, "response_invalid"),
            (
                b'data: {"type":"response.completed","response":{}}\n\n'
                b'data: {"type":"response.completed","response":{}}\n\n',
                ProviderResponseInvalid, "response_invalid",
            ),
            (b'data: {"type":"response.completed","response":[]}\n\n', ProviderResponseInvalid, "response_invalid"),
            (
                b'data: {"type":"response.completed","response":{}}\n\n'
                b'data: {"type":"response.failed"}\n\n',
                ProviderTerminalFailure, "provider_failed",
            ),
            (b'data: [DONE]\n\n', ProviderStreamIncomplete, "indeterminate"),
        ]
        for index, (body, exception, status) in enumerate(cases):
            with self.subTest(index=index):
                ledger = PersistentRunLedger(Path(self.tempdir.name) / f"ledger-{index}.json")
                calls = 0
                def opener(_req, timeout):
                    nonlocal calls
                    calls += 1
                    return Response(body)
                transport = NousTransport(opener=opener, ledger=ledger)
                with self.assertRaises(exception):
                    transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
                self.assertEqual(calls, 1)
                self.assertEqual(ledger.snapshot()["requests"][0]["status"], status)

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_terminal_provider_receipts_preserve_usage_and_kind(self, _token):
        for index, (event_type, status) in enumerate([
            ("response.failed", "provider_failed"),
            ("response.incomplete", "provider_incomplete"),
        ]):
            with self.subTest(event_type=event_type):
                response = {
                    "id": f"terminal-{index}", "model": "moonshotai/kimi-k3",
                    "usage": {"input_tokens": 100, "output_tokens": 4096},
                }
                body = b"data: " + json.dumps({"type": event_type, "response": response}).encode() + b"\n\n"
                ledger = PersistentRunLedger(Path(self.tempdir.name) / f"terminal-{index}.json")
                transport = NousTransport(opener=lambda _req, timeout: Response(body), ledger=ledger)
                with self.assertRaises(ProviderTerminalFailure):
                    transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
                entry = ledger.snapshot()["requests"][0]
                self.assertEqual(entry["status"], status)
                self.assertEqual(entry["receipt"]["usage"], response["usage"])
                self.assertNotEqual(entry["receipt"]["response_id_sha256"], response["id"])

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_provider_receipt_allowlists_usage_counters(self, _token):
        response = {
            "id": "r-sanitized", "model": "moonshotai/kimi-k3",
            "usage": {
                "input_tokens": 10, "output_tokens": 2,
                "reflected_prompt": "must not persist",
                "nested": {"output": "must not persist"},
            },
            "output": [],
        }
        transport = self.transport(lambda _req, timeout: Response(json.dumps(response).encode()))
        transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(
            transport.ledger.snapshot()["requests"][0]["receipt"]["usage"],
            {"input_tokens": 10, "output_tokens": 2},
        )

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_success_rejects_missing_or_malformed_usage(self, _token):
        for index, usage in enumerate((None, "bad", {"input_tokens": True, "output_tokens": 1})):
            response = {"id": f"bad-usage-{index}", "model": "moonshotai/kimi-k3", "output": []}
            if usage is not None:
                response["usage"] = usage
            ledger = PersistentRunLedger(Path(self.tempdir.name) / f"bad-usage-{index}.json")
            transport = NousTransport(
                opener=lambda _req, timeout, body=json.dumps(response).encode(): Response(body),
                ledger=ledger,
            )
            with self.assertRaises(ProviderResponseInvalid):
                transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
            self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_first_over_cap_response_stops_before_another_network_call(self, _token):
        for index, usage in enumerate((
            {"input_tokens": 1_048_577, "output_tokens": 1},
            {"input_tokens": 1, "output_tokens": 4097},
        )):
            calls = 0
            def opener(_req, timeout):
                nonlocal calls
                calls += 1
                return Response(json.dumps({
                    "id": f"over-cap-{index}", "model": "moonshotai/kimi-k3",
                    "usage": usage, "output": [],
                }).encode())
            ledger = PersistentRunLedger(Path(self.tempdir.name) / f"over-cap-{index}.json")
            transport = NousTransport(opener=opener, ledger=ledger)
            with self.assertRaises(ProviderResponseInvalid):
                transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
            self.assertEqual(calls, 1)
            self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    @patch("k3trial.nous_transport.MAX_EVENT_BYTES", 32)
    @patch("k3trial.nous_transport.MAX_PROVIDER_BYTES", 64)
    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_provider_byte_ceilings_fail_closed(self, _token):
        cases = [
            b"data: " + b"x" * 40 + b"\n",
            b"{\"x\":\"" + b"x" * 70 + b"\"}",
            b"event: x\n" * 8,
        ]
        for index, body in enumerate(cases):
            with self.subTest(index=index):
                ledger = PersistentRunLedger(Path(self.tempdir.name) / f"bounded-{index}.json")
                calls = 0
                def opener(_req, timeout):
                    nonlocal calls
                    calls += 1
                    return Response(body)
                transport = NousTransport(opener=opener, ledger=ledger)
                with self.assertRaises(ProviderResponseInvalid):
                    transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
                self.assertEqual(calls, 1)
                self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_fifth_call_is_rejected_before_network(self, _token):
        def opener(req, timeout):
            return Response(json.dumps({
                "id": "r", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 1, "output_tokens": 1},
                "output": [{"type": "message", "content": [
                    {"type": "output_text", "text": '{"status":"complete","records":{},"tombstones":{},"scoped":{}}'}
                ]}],
            }).encode())
        transport = self.transport(opener)
        transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        transport._prior_ids["stage-a-10"] = "r"
        transport._call_ids["stage-a-10"] = []
        transport(StageARequest("stage-a-10", 2, "moonshotai/kimi-k3", {"tool_results": [], "prior_response_id": "ignored"}))
        transport(StageARequest("stage-a-90", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        transport._prior_ids["stage-a-90"] = "r"
        transport._call_ids["stage-a-90"] = []
        transport(StageARequest("stage-a-90", 2, "moonshotai/kimi-k3", {"tool_results": [], "prior_response_id": "ignored"}))
        with self.assertRaises(StageAProtocolError):
            transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_ledger_survives_reinstantiation_and_failure_is_not_retried(self, _token):
        calls = 0
        def failing(req, timeout):
            nonlocal calls
            calls += 1
            raise TimeoutError("indeterminate")
        transport = self.transport(failing)
        with self.assertRaises(TimeoutError):
            transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(calls, 1)
        snapshot = PersistentRunLedger(self.ledger_path).snapshot()
        self.assertEqual(snapshot["requests"][0]["status"], "indeterminate")
        replacement = self.transport(failing)
        with self.assertRaises(StageAProtocolError):
            replacement(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(calls, 1)

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_rejects_model_and_token_overrides_before_auth_or_network(self, _token):
        calls = 0
        def opener(req, timeout):
            nonlocal calls
            calls += 1
            raise AssertionError("network must not be reached")
        transport = self.transport(opener)
        bad = [
            StageARequest("stage-a-10", 1, "other", {"trace": "x", "instruction": {}}),
            StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}, max_output_tokens=4097),
            StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}, max_output_tokens=True),
        ]
        for request in bad:
            with self.assertRaises(StageAProtocolError):
                transport(request)
        self.assertEqual(calls, 0)
        _token.assert_not_called()

    def test_ledger_serializes_concurrent_first_admission(self):
        outcomes = []
        lock = threading.Lock()
        def contend():
            try:
                value = PersistentRunLedger(self.ledger_path).admit("stage-a-10", 1)
            except StageAProtocolError:
                value = "rejected"
            with lock:
                outcomes.append(value)
        threads = [threading.Thread(target=contend) for _ in range(8)]
        for thread in threads: thread.start()
        for thread in threads: thread.join()
        self.assertEqual(outcomes.count(1), 1)
        self.assertEqual(outcomes.count("rejected"), 7)

    @patch("k3trial.nous_transport._token", side_effect=RuntimeError("auth unavailable"))
    def test_auth_failure_does_not_consume_paid_admission(self, _token):
        transport = self.transport(lambda *_args, **_kwargs: None)
        with self.assertRaises(RuntimeError):
            transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(PersistentRunLedger(self.ledger_path).snapshot()["requests"], [])

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_malformed_provider_output_gets_terminal_invalid_receipt(self, _token):
        def opener(req, timeout):
            response = {
                "id": "r1", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 1, "output_tokens": 1},
                "output": [{"type": "function_call", "call_id": "dup", "name": "apply_patch", "arguments": "[]"}],
            }
            return Response(json.dumps(response).encode())
        transport = self.transport(opener)
        with self.assertRaises(StageAProtocolError):
            transport(StageARequest("stage-a-10", 1, "moonshotai/kimi-k3", {"trace": "x", "instruction": {}}))
        self.assertEqual(transport.ledger.snapshot()["requests"][0]["status"], "response_invalid")

    def test_postflight_requires_four_valid_received_usage_receipts(self):
        catalog = {
            "pricing": {"input_usd_per_million_tokens": "2.40", "output_usd_per_million_tokens": "12.00"}
        }
        receipts = [
            {"run_id": run_id, "round": round_number, "usage": {"input_tokens": 100, "output_tokens": 10}}
            for run_id, round_number in (("stage-a-10", 1), ("stage-a-10", 2), ("stage-a-90", 1), ("stage-a-90", 2))
        ]
        ledger = {"requests": [{"status": "received"} for _ in range(4)]}
        self.assertEqual(validate_postflight(receipts, ledger, catalog), "0.0014400")
        receipts[0]["usage"]["output_tokens"] = 4097
        with self.assertRaises(StageAProtocolError):
            validate_postflight(receipts, ledger, catalog)

    @patch("k3trial.nous_transport._token", return_value=b"secret")
    def test_full_four_call_stage_a_rehearsal(self, _token):
        fixture_path = Path(__file__).parents[1] / "artifacts" / "stage-a-frozen" / "fixture.json"
        fixture = json.loads(fixture_path.read_text())
        tool_output = []
        for index, (path, values) in enumerate(fixture["expected"]["files"].items()):
            tool_output.append({
                "type": "function_call", "call_id": f"patch-{index}", "name": "apply_patch",
                "arguments": json.dumps({
                    "path": path, "expected_sha256": values["initial_sha256"],
                    "replacement": values["target_content"],
                }),
            })
        tool_output.append({
            "type": "function_call", "call_id": "checks", "name": "run_checks",
            "arguments": json.dumps({"check_ids": ["records-current", "tombstones-absent", "files-hashed"]}),
        })
        audit = {
            "status": "complete",
            "records": fixture["expected"]["records"],
            "tombstones": {key: "absent" for key in fixture["expected"]["tombstones"]},
            "scoped": fixture["expected"]["scoped"],
        }
        replies = iter([
            {"id": "short-tools", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 100, "output_tokens": 10}, "output": tool_output},
            {"id": "short-audit", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 100, "output_tokens": 10}, "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(audit)}]}]},
            {"id": "long-tools", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 100, "output_tokens": 10}, "output": tool_output},
            {"id": "long-audit", "model": "moonshotai/kimi-k3", "usage": {"input_tokens": 100, "output_tokens": 10}, "output": [
                {"type": "message", "content": [{"type": "output_text", "text": json.dumps(audit)}]}]},
        ])
        calls = []
        def opener(req, timeout):
            calls.append(json.loads(req.data))
            return Response(json.dumps(next(replies)).encode())
        transport = self.transport(opener)
        result = run_stage_a(fixture=fixture, traces={"10%": "short", "90%": "long"}, transport=transport)
        self.assertEqual(len(calls), 4)
        self.assertEqual(result["comparison"]["decision"], "CONTINUE")
        self.assertTrue(all(run["score"]["file_task_accuracy"] == 1.0 for run in result["runs"]))
        self.assertEqual([entry["status"] for entry in transport.ledger.snapshot()["requests"]], ["received"] * 4)


if __name__ == "__main__":
    unittest.main()

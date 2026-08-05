import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from k3trial.diagnose_deepseek_tool_path import (
    EXPECTED,
    MAX_TOKENS,
    MODEL,
    TOOLS,
    _call,
    _validate_first,
    _validate_second,
    run_diagnostic,
)
from k3trial.nous_transport import PersistentRunLedger, ProviderResponseInvalid


def response(*, content=None, tool_calls=None):
    return {
        "id": "diagnostic-response",
        "model": MODEL,
        "usage": {"prompt_tokens": 4, "completion_tokens": 2},
        "choices": [{
            "finish_reason": "tool_calls" if tool_calls else "stop",
            "message": {
                "role": "assistant",
                "content": content,
                "tool_calls": tool_calls or [],
            },
        }],
        "diagnostic": {
            "schema": 1,
            "chunk_count": 2,
            "saw_finish_reason": True,
            "saw_usage": True,
            "tool_call_count": len(tool_calls or []),
        },
    }


class DeepSeekDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.ledger = PersistentRunLedger(
            Path(self.tempdir.name) / "ledger.json", expected_requests=EXPECTED,
            authorization_ceiling_usd="0.01",
        )

    def tearDown(self):
        self.tempdir.cleanup()

    def test_probe_contract_is_fixed_and_small(self):
        self.assertEqual(MODEL, "deepseek/deepseek-v4-flash-0731")
        self.assertEqual(MAX_TOKENS, 128)
        self.assertEqual(EXPECTED, (("deepseek-tool", 1), ("deepseek-tool", 2)))
        self.assertEqual(TOOLS[0]["function"]["name"], "echo_probe")
        self.assertTrue(TOOLS[0]["function"]["strict"])

    @patch("k3trial.diagnose_deepseek_tool_path._token", return_value=b"secret")
    @patch("k3trial.diagnose_deepseek_tool_path._sdk_chat_response")
    def test_invalid_tool_semantics_are_not_marked_received(self, sdk, _token):
        sdk.return_value = response(tool_calls=[{
            "id": "call-1",
            "type": "function",
            "function": {"name": "echo_probe", "arguments": '{"value":"WRONG"}'},
        }])
        with self.assertRaises(ProviderResponseInvalid):
            _call({}, ledger=self.ledger, round_number=1, validate=_validate_first)
        self.assertEqual(
            self.ledger.snapshot()["requests"][0]["status"], "response_invalid"
        )

    @patch("k3trial.diagnose_deepseek_tool_path._token", return_value=b"secret")
    @patch("k3trial.diagnose_deepseek_tool_path._sdk_chat_response")
    def test_missing_response_id_is_determinate_invalid(self, sdk, _token):
        sdk.return_value = response(content="K3_OK")
        sdk.return_value["id"] = None
        with self.assertRaises(ProviderResponseInvalid):
            _call({}, ledger=self.ledger, round_number=1, validate=_validate_second)
        self.assertEqual(
            self.ledger.snapshot()["requests"][0]["status"], "response_invalid"
        )

    @patch("k3trial.diagnose_deepseek_tool_path._token", return_value=b"secret")
    @patch("k3trial.diagnose_deepseek_tool_path._sdk_chat_response")
    def test_valid_rounds_receive_only_sanitized_receipts(self, sdk, _token):
        sdk.side_effect = [
            response(tool_calls=[{
                "id": "call-1",
                "type": "function",
                "function": {"name": "echo_probe", "arguments": '{"value":"K3_OK"}'},
            }]),
            response(content="K3_OK"),
        ]
        _call({}, ledger=self.ledger, round_number=1, validate=_validate_first)
        _call({}, ledger=self.ledger, round_number=2, validate=_validate_second)
        snapshot = self.ledger.snapshot()
        self.assertEqual([row["status"] for row in snapshot["requests"]], ["received", "received"])
        self.assertNotIn("call-1", str(snapshot))
        self.assertNotIn("K3_OK", str(snapshot))

    @patch("k3trial.diagnose_deepseek_tool_path._token", return_value=b"secret")
    @patch("k3trial.diagnose_deepseek_tool_path._sdk_chat_response")
    def test_end_to_end_probe_builds_exact_two_round_contract(self, sdk, _token):
        sdk.side_effect = [
            response(tool_calls=[{
                "id": "call-1",
                "type": "function",
                "function": {"name": "echo_probe", "arguments": '{"value":"K3_OK"}'},
            }]),
            response(content="K3_OK"),
        ]
        root = Path(self.tempdir.name)
        authorization = root / "authorization.json"
        authorization.write_text(json.dumps({
            "authorized": True,
            "model": MODEL,
            "request_count": 2,
            "retry_count": 0,
            "output_tokens_per_request": 128,
            "maximum_usd": "0.01",
            "source": "test:explicit",
        }))
        output = root / "result.json"
        result = run_diagnostic(
            output_path=output,
            ledger_path=root / "run-ledger.json",
            authorization_path=authorization,
        )
        self.assertTrue(output.exists())
        self.assertEqual(result["request_count"], 2)
        first, second = [call.args[0] for call in sdk.call_args_list]
        self.assertEqual(first["tool_choice"], "required")
        self.assertEqual(second["tool_choice"], "none")
        self.assertEqual(first["tools"], second["tools"])
        self.assertEqual(first["max_tokens"], second["max_tokens"])
        self.assertEqual(second["messages"][-2], {
            "role": "tool", "tool_call_id": "call-1", "content": '{"value":"K3_OK"}'
        })
        self.assertNotIn("call-1", output.read_text())

    @patch("k3trial.diagnose_deepseek_tool_path._token", return_value=b"secret")
    @patch("k3trial.diagnose_deepseek_tool_path._sdk_chat_response")
    def test_second_round_failure_writes_no_success_artifact(self, sdk, _token):
        sdk.side_effect = [
            response(tool_calls=[{
                "id": "call-1", "type": "function",
                "function": {"name": "echo_probe", "arguments": '{"value":"K3_OK"}'},
            }]),
            TimeoutError("lost"),
        ]
        root = Path(self.tempdir.name)
        authorization = root / "authorization.json"
        authorization.write_text(json.dumps({
            "authorized": True, "model": MODEL, "request_count": 2,
            "retry_count": 0, "output_tokens_per_request": 128,
            "maximum_usd": "0.01", "source": "test:explicit",
        }))
        output = root / "result.json"
        ledger_path = root / "failure-ledger.json"
        with self.assertRaises(TimeoutError):
            run_diagnostic(
                output_path=output, ledger_path=ledger_path,
                authorization_path=authorization,
            )
        self.assertFalse(output.exists())
        ledger = PersistentRunLedger(
            ledger_path, expected_requests=EXPECTED, authorization_ceiling_usd="0.01"
        ).snapshot()
        self.assertEqual([row["status"] for row in ledger["requests"]], ["received", "indeterminate"])


if __name__ == "__main__":
    unittest.main()

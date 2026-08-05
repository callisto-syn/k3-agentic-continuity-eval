import io
import json
import tempfile
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from k3trial.chat_transport import ChatCompletionsTransport, _chat_response, _sdk_chat_response
from k3trial.nous_transport import (
    PersistentRunLedger, ProviderResponseInvalid, ProviderStreamIncomplete,
    ProviderTerminalFailure,
)
from k3trial.stage_a_runner import MODEL, StageAProtocolError, StageARequest


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def sse(response):
    chunks = [
        {"id": response["id"], "model": response["model"], "choices": [{"delta": response["choices"][0]["message"], "finish_reason": None}]},
        {"id": response["id"], "model": response["model"], "choices": [{"delta": {}, "finish_reason": response["choices"][0]["finish_reason"]}]},
        {"id": response["id"], "model": response["model"], "choices": [], "usage": response["usage"]},
    ]
    return b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"


class ChatTransportTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tempdir.cleanup()

    def ledger(self, name="ledger.json"):
        return PersistentRunLedger(Path(self.tempdir.name) / name)

    def test_reconstructs_chat_sse_tool_call(self):
        value = _chat_response(Response(sse({
            "id": "r1", "model": "test/model", "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "run_checks", "arguments": '{"check_ids":["records-current"]}'}}]}}],
        })))
        self.assertEqual(value["choices"][0]["message"]["tool_calls"][0]["id"], "c1")
        self.assertEqual(value["usage"]["prompt_tokens"], 10)

    def test_reconstructs_interleaved_fragmented_tool_calls(self):
        chunks = [
            {"id": "r", "model": MODEL, "choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call-", "function": {"name": "run_", "arguments": '{"check_'}},
                {"index": 1, "id": "edit-", "function": {"name": "apply_", "arguments": '{"path":"a",'}},
            ]}, "finish_reason": None}]},
            {"id": "r", "model": MODEL, "choices": [{"delta": {"tool_calls": [
                {"index": 1, "id": "1", "function": {"name": "patch", "arguments": '"expected_sha256":"b","replacement":"c"}'}},
                {"index": 0, "id": "1", "function": {"name": "checks", "arguments": 'ids":["records-current"]}'}},
            ]}, "finish_reason": None}]},
            {"id": "r", "model": MODEL, "choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
            {"id": "r", "model": MODEL, "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
        ]
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n" for chunk in chunks) + b"data: [DONE]\n\n"
        calls = _chat_response(Response(body))["choices"][0]["message"]["tool_calls"]
        self.assertEqual(calls[0]["id"], "call-1")
        self.assertEqual(calls[0]["function"], {"name": "run_checks", "arguments": '{"check_ids":["records-current"]}'})
        self.assertEqual(calls[1]["id"], "edit-1")
        self.assertEqual(calls[1]["function"]["name"], "apply_patch")

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_two_rounds_use_standard_chat_contract(self, _token):
        model = MODEL
        replies = iter([
            {"id": "r1", "model": model, "usage": {"prompt_tokens": 10, "completion_tokens": 2},
             "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                 "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": {"name": "run_checks", "arguments": '{"check_ids":["records-current"]}'}}]}}]},
            {"id": "r2", "model": model, "usage": {"prompt_tokens": 20, "completion_tokens": 5},
             "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": '{"status":"complete"}', "tool_calls": []}}]},
        ])
        sent = []
        def opener(request, timeout):
            sent.append(json.loads(request.data))
            return Response(sse(next(replies)))
        transport = ChatCompletionsTransport(opener=opener, ledger=self.ledger(), reasoning=False)
        first = transport(StageARequest("stage-a-10", 1, model, {"trace": "trace", "instruction": {}}))
        second = transport(StageARequest("stage-a-10", 2, model, {"tool_results": [{"ok": True}]}))
        self.assertEqual(first["tool_calls"][0]["name"], "run_checks")
        self.assertEqual(second["audit"], {"status": "complete"})
        self.assertEqual(sent[0]["max_tokens"], 4096)
        self.assertNotIn("max_output_tokens", sent[0])
        self.assertEqual(sent[1]["messages"][-2]["role"], "tool")
        self.assertEqual(sent[1]["messages"][-2]["tool_call_id"], "c1")
        self.assertEqual(sent[1]["tool_choice"], "none")
        self.assertEqual(sent[1]["tools"], sent[0]["tools"])
        self.assertEqual([item["status"] for item in transport.ledger.snapshot()["requests"]], ["received", "received"])

    def test_sdk_path_uses_parsed_chunks_and_hashes_generation_id(self):
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 7, "completion_tokens": 2})
        chunks = [
            SimpleNamespace(id="r", model=MODEL, usage=None, choices=[SimpleNamespace(
                finish_reason=None,
                delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
                    index=0, id="call-1", function=SimpleNamespace(
                        name="run_", arguments='{"check_ids":['
                    )
                )]),
            )]),
            SimpleNamespace(id="r", model=MODEL, usage=None, choices=[SimpleNamespace(
                finish_reason="tool_calls", delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
                    index=0, id=None, function=SimpleNamespace(
                        name="checks", arguments='"records-current"]}'
                    )
                )])
            )]),
            SimpleNamespace(id="r", model=MODEL, usage=usage, choices=[]),
        ]
        class Stream(list):
            pass
        stream = Stream(chunks)
        stream.response = SimpleNamespace(headers={"x-generation-id": "provider-secret-id"})
        created = []
        class Factory:
            def __init__(self, **kwargs):
                self.kwargs = kwargs
                created.append(kwargs)
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **payload: (
                    created.append(payload) or stream
                )))
        value = _sdk_chat_response(
            {"model": MODEL, "messages": [{"role": "user", "content": "probe"}],
             "stream": True, "reasoning": {"enabled": False}},
            "secret", client_factory=Factory,
        )
        self.assertEqual(value["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(value["choices"][0]["message"]["tool_calls"][0]["function"], {
            "name": "run_checks", "arguments": '{"check_ids":["records-current"]}'
        })
        self.assertEqual(value["diagnostic"]["chunk_count"], 3)
        self.assertNotIn("provider-secret-id", json.dumps(value))
        self.assertEqual(len(value["diagnostic"]["generation_id_sha256"]), 64)
        self.assertEqual(created[0]["base_url"], "https://inference-api.nousresearch.com/v1")
        self.assertEqual(created[0]["max_retries"], 0)
        self.assertEqual(created[0]["timeout"], 900)
        self.assertEqual(created[0]["default_headers"]["Accept"], "text/event-stream")
        self.assertEqual(created[1], {
            "model": MODEL, "messages": [{"role": "user", "content": "probe"}],
            "stream": True, "extra_body": {"reasoning": {"enabled": False}}
        })
        from openai.resources.chat.completions.completions import Completions
        import inspect
        inspect.signature(Completions.create).bind(object(), **created[1])

    def test_sdk_incomplete_stream_carries_sanitized_diagnostic(self):
        class Stream(list):
            pass
        stream = Stream([SimpleNamespace(
            id="r", model=MODEL, usage=None, choices=[SimpleNamespace(
                finish_reason=None,
                delta=SimpleNamespace(content="partial secret text", tool_calls=[]),
            )],
        )])
        stream.response = SimpleNamespace(headers={"X-Generation-Id": "generation-secret"})
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: stream))
        with self.assertRaises(ProviderStreamIncomplete) as raised:
            _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)
        receipt = raised.exception.diagnostic_receipt
        self.assertEqual(receipt["saw_finish_reason"], False)
        self.assertEqual(receipt["saw_usage"], False)
        self.assertNotIn("partial secret text", json.dumps(receipt))

    def test_sdk_accepts_openrouter_nested_finish_reason(self):
        usage = SimpleNamespace(model_dump=lambda: {"prompt_tokens": 1, "completion_tokens": 1})
        chunks = [
            SimpleNamespace(id="r", model=MODEL, usage=None, choices=[SimpleNamespace(
                finish_reason=None,
                delta=SimpleNamespace(
                    content="ok", tool_calls=[], finish_reason="stop", model_extra={}
                ),
            )], model_extra={}),
            SimpleNamespace(id="r", model=MODEL, usage=usage, choices=[], model_extra={}),
        ]
        class Stream(list):
            pass
        stream = Stream(chunks)
        stream.response = SimpleNamespace(headers={})
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: stream))
        value = _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)
        self.assertEqual(value["choices"][0]["finish_reason"], "stop")
        self.assertEqual(value["diagnostic"]["finish_reason_location"], "delta")

    def test_sdk_rejects_openrouter_midstream_error_without_leaking_it(self):
        class Stream(list):
            pass
        stream = Stream([SimpleNamespace(
            id="r", model=MODEL, usage=None, choices=[],
            model_extra={"error": {"message": "provider secret detail"}},
        )])
        stream.response = SimpleNamespace(headers={})
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: stream))
        with self.assertRaises(ProviderTerminalFailure) as raised:
            _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)
        self.assertNotIn("provider secret detail", str(raised.exception))

    def test_sdk_maps_real_openai_stream_error_and_keeps_correlation_hash(self):
        import httpx
        from openai import APIError

        class Stream:
            response = SimpleNamespace(headers={"x-generation-id": "provider-correlation-secret"})
            def __iter__(self):
                yield SimpleNamespace(
                    id="r", model=MODEL, usage=None, choices=[], model_extra={}
                )
                raise APIError(
                    "secret provider body", httpx.Request("POST", "https://example.invalid"),
                    body={"message": "secret provider body"},
                )
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: Stream()))
        with self.assertRaises(ProviderTerminalFailure) as raised:
            _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)
        receipt = raised.exception.diagnostic_receipt
        self.assertEqual(receipt["chunk_count"], 1)
        self.assertEqual(len(receipt["generation_id_sha256"]), 64)
        self.assertNotIn("secret provider body", json.dumps(receipt))
        self.assertNotIn("secret provider body", "".join(traceback.format_exception(raised.exception)))

    def test_sdk_leaves_midstream_connection_failure_indeterminate(self):
        import httpx
        from openai import APIConnectionError

        class Stream:
            response = SimpleNamespace(headers={"x-generation-id": "provider-correlation-secret"})
            def __iter__(self):
                yield SimpleNamespace(
                    id="r", model=MODEL, usage=None, choices=[], model_extra={}
                )
                raise APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: Stream()))
        with self.assertRaises(APIConnectionError):
            _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)

    @patch("k3trial.chat_transport.MAX_PROVIDER_BYTES", 5)
    def test_sdk_tool_call_ids_count_toward_aggregate_byte_ceiling(self):
        class Stream(list):
            pass
        stream = Stream([
            SimpleNamespace(id="r", model=MODEL, usage=None, model_extra={}, choices=[SimpleNamespace(
                finish_reason=None, delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
                    index=0, id="abc", function=SimpleNamespace(name=None, arguments=None)
                )])
            )]),
            SimpleNamespace(id="r", model=MODEL, usage=None, model_extra={}, choices=[SimpleNamespace(
                finish_reason=None, delta=SimpleNamespace(content=None, tool_calls=[SimpleNamespace(
                    index=0, id="def", function=SimpleNamespace(name=None, arguments=None)
                )])
            )]),
        ])
        stream.response = SimpleNamespace(headers={})
        class Factory:
            def __init__(self, **_kwargs):
                self.chat = SimpleNamespace(completions=SimpleNamespace(create=lambda **_payload: stream))
        with self.assertRaises(ProviderResponseInvalid):
            _sdk_chat_response({"stream": True}, "secret", client_factory=Factory)

    def test_missing_done_is_indeterminate_shape(self):
        body = b'data: {"id":"r","model":"m","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
        with self.assertRaises(ProviderStreamIncomplete):
            _chat_response(Response(body))

    def test_malformed_usage_never_becomes_received(self):
        model = MODEL
        response = {"id": "r", "model": model, "usage": {"prompt_tokens": 1, "completion_tokens": "bad"},
                    "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "{}", "tool_calls": []}}]}
        ledger = self.ledger("bad.json")
        with patch("k3trial.chat_transport._token", return_value=b"secret"):
            transport = ChatCompletionsTransport(opener=lambda *_args, **_kwargs: Response(sse(response)), ledger=ledger)
            with self.assertRaises(ProviderResponseInvalid):
                transport(StageARequest("stage-a-10", 1, model, {"trace": "x", "instruction": {}}))
        self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    @patch("k3trial.chat_transport._token", side_effect=RuntimeError("auth unavailable"))
    def test_auth_failure_does_not_admit_or_call_network(self, _token):
        calls = 0
        def opener(*_args, **_kwargs):
            nonlocal calls
            calls += 1
        ledger = self.ledger("auth.json")
        transport = ChatCompletionsTransport(opener=opener, ledger=ledger)
        with self.assertRaises(RuntimeError):
            transport(StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}))
        self.assertEqual(calls, 0)
        self.assertEqual(ledger.snapshot()["requests"], [])

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_network_failure_is_indeterminate_and_not_replayable(self, _token):
        calls = 0
        def opener(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise TimeoutError("lost")
        ledger = self.ledger("timeout.json")
        with self.assertRaises(TimeoutError):
            ChatCompletionsTransport(opener=opener, ledger=ledger)(
                StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}})
            )
        self.assertEqual(calls, 1)
        self.assertEqual(ledger.snapshot()["requests"][0]["status"], "indeterminate")
        with self.assertRaises(StageAProtocolError):
            ChatCompletionsTransport(opener=opener, ledger=ledger)(
                StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}})
            )
        self.assertEqual(calls, 1)

    def test_hostile_request_overrides_rejected_before_auth_or_network(self):
        for request in (
            StageARequest("stage-a-10", 1, "other/model", {"trace": "x", "instruction": {}}),
            StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}, retry=True),
            StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}, max_output_tokens=4095),
        ):
            with patch("k3trial.chat_transport._token") as token:
                with self.assertRaises(StageAProtocolError):
                    ChatCompletionsTransport(opener=lambda *_a, **_k: self.fail("network called"), ledger=self.ledger(str(id(request))))(request)
                token.assert_not_called()

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_length_preserves_sanitized_usage_receipt(self, _token):
        response = {"id": "limited", "model": MODEL, "usage": {"prompt_tokens": 12, "completion_tokens": 4096, "raw": "drop"},
                    "choices": [{"finish_reason": "length", "message": {"role": "assistant", "content": None, "tool_calls": []}}]}
        ledger = self.ledger("length.json")
        transport = ChatCompletionsTransport(opener=lambda *_a, **_k: Response(sse(response)), ledger=ledger)
        with self.assertRaises(ProviderTerminalFailure):
            transport(StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}))
        entry = ledger.snapshot()["requests"][0]
        self.assertEqual(entry["status"], "provider_incomplete")
        self.assertEqual(entry["receipt"]["usage"], {"input_tokens": 12, "output_tokens": 4096})

    @patch("k3trial.chat_transport.MAX_EVENT_BYTES", 32)
    @patch("k3trial.chat_transport.MAX_PROVIDER_BYTES", 64)
    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_event_and_aggregate_byte_ceilings_fail_closed(self, _token):
        for index, body in enumerate((b"data: " + b"x" * 40 + b"\n", b"event: x\n" * 8)):
            ledger = self.ledger(f"bound-{index}.json")
            calls = 0
            def opener(*_args, **_kwargs):
                nonlocal calls
                calls += 1
                return Response(body)
            with self.assertRaises(ProviderResponseInvalid):
                ChatCompletionsTransport(opener=opener, ledger=ledger)(
                    StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}})
                )
            self.assertEqual(calls, 1)
            self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    def test_malformed_stream_shapes_fail_closed(self):
        cases = (
            b"data: not-json\n\ndata: [DONE]\n\n",
            b"data: []\n\ndata: [DONE]\n\n",
            b'data: {"error":{"message":"no"}}\n\n',
            b'data: {"id":"r","model":"m","choices":[{},{}]}\n\ndata: [DONE]\n\n',
            b'data: {"id":"r","model":"m","choices":[{"delta":[],"finish_reason":null}]}\n\ndata: [DONE]\n\n',
            b'data: {"id":"r","model":"m","choices":[{"delta":{"tool_calls":[{"index":true}]} ,"finish_reason":null}]}\n\ndata: [DONE]\n\n',
            b'data: {"id":"r","model":"m","choices":[{"delta":{"tool_calls":[{"index":-1}]} ,"finish_reason":null}]}\n\ndata: [DONE]\n\n',
        )
        for index, body in enumerate(cases):
            with self.subTest(index=index):
                with self.assertRaises((ProviderResponseInvalid, ProviderTerminalFailure)):
                    _chat_response(Response(body))

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_four_ordered_calls_then_fifth_rejected_before_network(self, _token):
        tool = {"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "c", "type": "function", "function": {"name": "run_checks", "arguments": '{"check_ids":["records-current"]}'}}
        ]}
        audit = {"role": "assistant", "content": "{}", "tool_calls": []}
        replies = iter([
            {"id": "r1", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [{"finish_reason": "tool_calls", "message": tool}]},
            {"id": "r2", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [{"finish_reason": "stop", "message": audit}]},
            {"id": "r3", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [{"finish_reason": "tool_calls", "message": tool}]},
            {"id": "r4", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [{"finish_reason": "stop", "message": audit}]},
        ])
        calls = 0
        def opener(*_args, **_kwargs):
            nonlocal calls
            calls += 1
            return Response(sse(next(replies)))
        transport = ChatCompletionsTransport(opener=opener, ledger=self.ledger("four.json"))
        for run_id in ("stage-a-10", "stage-a-90"):
            transport(StageARequest(run_id, 1, MODEL, {"trace": "x", "instruction": {}}))
            transport(StageARequest(run_id, 2, MODEL, {"tool_results": [{"ok": True}]}))
        with self.assertRaises(StageAProtocolError):
            transport(StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}))
        self.assertEqual(calls, 4)
        self.assertEqual([row["status"] for row in transport.ledger.snapshot()["requests"]], ["received"] * 4)

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_malformed_provider_semantics_are_response_invalid(self, _token):
        cases = (
            b'data: {"id":"r","model":"moonshotai/kimi-k3","choices":[{"delta":{"tool_calls":[{"index":0,"function":"bad"}]},"finish_reason":null}]}\n\ndata: [DONE]\n\n',
            sse({"id": "r", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                 "choices": [{"finish_reason": "stop", "message": "bad"}]}),
            sse({"id": "r", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                 "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                     "tool_calls": [{"index": 0, "id": "c", "function": {"name": "run_checks", "arguments": "{"}}]}}]}),
        )
        for index, body in enumerate(cases):
            ledger = self.ledger(f"semantic-{index}.json")
            calls = 0
            def opener(*_args, **_kwargs):
                nonlocal calls
                calls += 1
                return Response(body)
            with self.assertRaises((ProviderResponseInvalid, json.JSONDecodeError)):
                ChatCompletionsTransport(opener=opener, ledger=ledger)(
                    StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}})
                )
            self.assertEqual(calls, 1)
            self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_malformed_round_two_audit_is_response_invalid(self, _token):
        first = {"id": "r1", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                 "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                     "tool_calls": [{"index": 0, "id": "c", "function": {"name": "run_checks", "arguments": '{"check_ids":["records-current"]}'}}]}}]}
        second = {"id": "r2", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                  "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "{", "tool_calls": []}}]}
        replies = iter((first, second))
        ledger = self.ledger("audit.json")
        transport = ChatCompletionsTransport(opener=lambda *_a, **_k: Response(sse(next(replies))), ledger=ledger)
        transport(StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}}))
        with self.assertRaises(json.JSONDecodeError):
            transport(StageARequest("stage-a-10", 2, MODEL, {"tool_results": [{"ok": True}]}))
        self.assertEqual(ledger.snapshot()["requests"][1]["status"], "response_invalid")

    @patch("k3trial.chat_transport._token", return_value=b"secret")
    def test_malformed_whole_json_shapes_are_response_invalid(self, _token):
        base = {"id": "r", "model": MODEL, "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        cases = (
            {**base, "choices": []},
            {**base, "choices": ["bad"]},
            {**base, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": "bad"}}]},
            {**base, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": ["bad"]}}]},
            {**base, "choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "tool_calls": [{"id": "c", "function": "bad"}]}}]},
        )
        for index, response in enumerate(cases):
            ledger = self.ledger(f"whole-json-{index}.json")
            calls = 0
            def opener(*_args, **_kwargs):
                nonlocal calls
                calls += 1
                return Response(json.dumps(response).encode())
            with self.assertRaises(ProviderResponseInvalid):
                ChatCompletionsTransport(opener=opener, ledger=ledger)(
                    StageARequest("stage-a-10", 1, MODEL, {"trace": "x", "instruction": {}})
                )
            self.assertEqual(calls, 1)
            self.assertEqual(ledger.snapshot()["requests"][0]["status"], "response_invalid")


if __name__ == "__main__":
    unittest.main()

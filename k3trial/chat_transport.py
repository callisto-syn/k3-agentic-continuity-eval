"""Bounded Chat Completions transport for Stage A provider trials."""

from __future__ import annotations

import hashlib
import json
import urllib.request
from typing import Any, Callable

from .nous_transport import (
    API_URL as RESPONSES_API_URL,
    CLIENT_USER_AGENT,
    MAX_EVENT_BYTES,
    MAX_INPUT_TOKENS,
    MAX_OUTPUT_TOKENS,
    MAX_PROVIDER_BYTES,
    PersistentRunLedger,
    ProviderResponseInvalid,
    ProviderStreamIncomplete,
    ProviderTerminalFailure,
    MODEL,
    TOOLS,
    _token,
)
from .stage_a_runner import StageAProtocolError, StageARequest


API_URL = RESPONSES_API_URL.removesuffix("/responses") + "/chat/completions"
BASE_URL = API_URL.removesuffix("/chat/completions")
MAX_STREAM_CHUNKS = 100_000


def _chat_tools() -> list[dict[str, Any]]:
    return [{
        "type": "function",
        "function": {
            key: value
            for key, value in tool.items()
            if key in ("name", "description", "parameters", "strict")
        },
    } for tool in TOOLS]


def _bounded_lines(raw: Any, *, initial_bytes: int = 0):
    total = initial_bytes
    while True:
        line = raw.readline(MAX_EVENT_BYTES + 1)
        if not isinstance(line, bytes):
            raise ProviderResponseInvalid("provider response body is not bytes")
        if not line:
            return
        total += len(line)
        if len(line) > MAX_EVENT_BYTES or total > MAX_PROVIDER_BYTES:
            raise ProviderResponseInvalid("provider stream exceeds byte ceiling")
        yield line


def _chat_response(raw: Any) -> dict[str, Any]:
    """Reconstruct one standard Chat Completions response from JSON or SSE."""
    first = raw.readline(MAX_EVENT_BYTES + 1)
    if not isinstance(first, bytes) or len(first) > MAX_EVENT_BYTES:
        raise ProviderResponseInvalid("provider response event exceeds byte ceiling")
    if first.lstrip().startswith(b"{"):
        rest = raw.read(MAX_PROVIDER_BYTES - len(first) + 1)
        if not isinstance(rest, bytes) or len(first) + len(rest) > MAX_PROVIDER_BYTES:
            raise ProviderResponseInvalid("provider response exceeds byte ceiling")
        try:
            value = json.loads(first + rest)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderResponseInvalid("provider response is malformed JSON") from exc
        if not isinstance(value, dict):
            raise ProviderResponseInvalid("provider response is not an object")
        return value

    response_id = None
    model = None
    finish_reason = None
    usage = None
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    done = False
    def lines():
        yield first
        yield from _bounded_lines(raw, initial_bytes=len(first))
    for line in lines():
        stripped = line.strip()
        if not stripped or stripped.startswith(b":") or not stripped.startswith(b"data:"):
            continue
        payload = stripped[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        try:
            chunk = json.loads(payload)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderResponseInvalid("provider stream event is malformed JSON") from exc
        if not isinstance(chunk, dict):
            raise ProviderResponseInvalid("provider stream event is not an object")
        if chunk.get("error") is not None:
            raise ProviderTerminalFailure("provider stream reported terminal failure", kind="failed")
        response_id = chunk.get("id", response_id)
        model = chunk.get("model", model)
        usage = chunk.get("usage") or usage
        choices = chunk.get("choices") or []
        if not isinstance(choices, list) or len(choices) > 1:
            raise ProviderResponseInvalid("provider stream choices are invalid")
        if not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ProviderResponseInvalid("provider stream choice is invalid")
        finish_reason = choice.get("finish_reason") or finish_reason
        delta = choice.get("delta")
        if delta is None:
            delta = {}
        if not isinstance(delta, dict):
            raise ProviderResponseInvalid("provider stream delta is invalid")
        if isinstance(delta.get("content"), str):
            content.append(delta["content"])
        for fragment in delta.get("tool_calls") or []:
            index = fragment.get("index") if isinstance(fragment, dict) else None
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ProviderResponseInvalid("provider tool-call fragment is invalid")
            item = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            if isinstance(fragment.get("id"), str):
                item["id"] += fragment["id"]
            function = fragment.get("function")
            if function is None:
                function = {}
            if not isinstance(function, dict):
                raise ProviderResponseInvalid("provider tool-call function fragment is invalid")
            if isinstance(function.get("name"), str):
                item["function"]["name"] += function["name"]
            if isinstance(function.get("arguments"), str):
                item["function"]["arguments"] += function["arguments"]
    if not done or finish_reason is None:
        raise ProviderStreamIncomplete("provider stream ended without a terminal chat choice")
    return {
        "id": response_id,
        "model": model,
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                "role": "assistant",
                "content": "".join(content) or None,
                "tool_calls": [calls[index] for index in sorted(calls)],
            },
        }],
        "usage": usage,
    }


def _sdk_chat_response(payload: dict[str, Any], token: str, *, client_factory=None) -> dict[str, Any]:
    """Consume Chat Completions through Hermes's installed OpenAI SDK.

    The SDK owns SSE framing and buffering. Only schema metadata and a hashed
    provider correlation ID survive; streamed text and arguments are returned
    in memory to the caller but are never written as diagnostics.
    """
    if client_factory is None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise StageAProtocolError(
                "OpenAI SDK unavailable; run with the installed Hermes Python"
            ) from exc
        client_factory = OpenAI
    client = client_factory(
        api_key=token,
        base_url=BASE_URL,
        default_headers={"User-Agent": CLIENT_USER_AGENT, "Accept": "text/event-stream"},
        timeout=900,
        max_retries=0,
    )
    sdk_payload = dict(payload)
    reasoning = sdk_payload.pop("reasoning", None)
    if reasoning is not None:
        extra_body = dict(sdk_payload.get("extra_body") or {})
        extra_body["reasoning"] = reasoning
        sdk_payload["extra_body"] = extra_body
    stream = client.chat.completions.create(**sdk_payload)
    response = getattr(stream, "response", None)
    headers = getattr(response, "headers", {}) or {}
    generation_id = headers.get("x-generation-id") or headers.get("X-Generation-Id")
    response_id = None
    model = None
    finish_reason = None
    usage = None
    content: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    chunk_count = 0
    accumulated_bytes = 0
    finish_reason_location = None

    def diagnostic() -> dict[str, Any]:
        value = {
            "schema": 1,
            "chunk_count": chunk_count,
            "saw_finish_reason": finish_reason is not None,
            "saw_usage": usage is not None,
            "tool_call_count": len(calls),
        }
        if finish_reason_location is not None:
            value["finish_reason_location"] = finish_reason_location
        if isinstance(generation_id, str) and generation_id:
            value["generation_id_sha256"] = hashlib.sha256(generation_id.encode()).hexdigest()
        return value

    iterator = iter(stream)
    while True:
        try:
            chunk = next(iterator)
        except StopIteration:
            break
        except Exception as exc:
            try:
                from openai import APIError
            except ImportError:
                APIError = ()
            # The SDK raises bare APIError for an explicit SSE `error` event.
            # Connection/time-out subclasses leave provider outcome unknown.
            if APIError and type(exc) is APIError:
                failure = ProviderTerminalFailure(
                    "provider SDK reported a stream failure", kind="failed"
                )
                failure.diagnostic_receipt = diagnostic()
                raise failure from None
            raise
        chunk_count += 1
        if chunk_count > MAX_STREAM_CHUNKS:
            raise ProviderResponseInvalid("provider stream exceeds chunk ceiling")
        extra = getattr(chunk, "model_extra", None)
        stream_error = getattr(chunk, "error", None)
        if stream_error is not None or (isinstance(extra, dict) and extra.get("error") is not None):
            failure = ProviderTerminalFailure(
                "provider stream reported terminal failure", kind="failed"
            )
            failure.diagnostic_receipt = diagnostic()
            raise failure
        chunk_response_id = getattr(chunk, "id", None)
        if isinstance(chunk_response_id, str):
            if len(chunk_response_id.encode()) > MAX_EVENT_BYTES:
                raise ProviderResponseInvalid("provider response id exceeds byte ceiling")
            response_id = chunk_response_id
        chunk_model = getattr(chunk, "model", None)
        if isinstance(chunk_model, str):
            if len(chunk_model.encode()) > MAX_EVENT_BYTES:
                raise ProviderResponseInvalid("provider model name exceeds byte ceiling")
            model = chunk_model
        chunk_usage = getattr(chunk, "usage", None)
        if chunk_usage is not None:
            usage = chunk_usage.model_dump() if hasattr(chunk_usage, "model_dump") else chunk_usage
        choices = getattr(chunk, "choices", None) or []
        if not choices:
            continue
        if len(choices) != 1:
            raise ProviderResponseInvalid("provider stream choices are invalid")
        choice = choices[0]
        standard_finish_reason = getattr(choice, "finish_reason", None)
        if standard_finish_reason:
            finish_reason = standard_finish_reason
            finish_reason_location = "choice"
        delta = getattr(choice, "delta", None)
        if delta is None:
            continue
        nested_finish_reason = getattr(delta, "finish_reason", None)
        if not nested_finish_reason:
            delta_extra = getattr(delta, "model_extra", None)
            if isinstance(delta_extra, dict):
                nested_finish_reason = delta_extra.get("finish_reason")
        if nested_finish_reason:
            if not isinstance(nested_finish_reason, str):
                raise ProviderResponseInvalid("provider finish reason is invalid")
            finish_reason = nested_finish_reason
            finish_reason_location = "delta"
        delta_content = getattr(delta, "content", None)
        if isinstance(delta_content, str):
            fragment_bytes = len(delta_content.encode())
            if fragment_bytes > MAX_EVENT_BYTES:
                raise ProviderResponseInvalid("provider content fragment exceeds byte ceiling")
            accumulated_bytes += fragment_bytes
            content.append(delta_content)
        for fragment in getattr(delta, "tool_calls", None) or []:
            index = getattr(fragment, "index", None)
            if isinstance(index, bool) or not isinstance(index, int) or index < 0:
                raise ProviderResponseInvalid("provider tool-call fragment is invalid")
            item = calls.setdefault(index, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            fragment_id = getattr(fragment, "id", None)
            if isinstance(fragment_id, str):
                fragment_bytes = len(fragment_id.encode())
                if fragment_bytes > MAX_EVENT_BYTES:
                    raise ProviderResponseInvalid("provider tool-call id fragment exceeds byte ceiling")
                accumulated_bytes += fragment_bytes
                item["id"] += fragment_id
            function = getattr(fragment, "function", None)
            if function is not None:
                name = getattr(function, "name", None)
                arguments = getattr(function, "arguments", None)
                if isinstance(name, str):
                    fragment_bytes = len(name.encode())
                    if fragment_bytes > MAX_EVENT_BYTES:
                        raise ProviderResponseInvalid("provider tool-name fragment exceeds byte ceiling")
                    accumulated_bytes += fragment_bytes
                    item["function"]["name"] += name
                if isinstance(arguments, str):
                    fragment_bytes = len(arguments.encode())
                    if fragment_bytes > MAX_EVENT_BYTES:
                        raise ProviderResponseInvalid("provider tool-argument fragment exceeds byte ceiling")
                    accumulated_bytes += fragment_bytes
                    item["function"]["arguments"] += arguments
        if accumulated_bytes > MAX_PROVIDER_BYTES:
            raise ProviderResponseInvalid("provider stream exceeds byte ceiling")
    diagnostic_receipt = diagnostic()
    if finish_reason is None or usage is None:
        exc = ProviderStreamIncomplete("provider stream ended without terminal metadata")
        exc.diagnostic_receipt = diagnostic_receipt
        raise exc
    return {
        "id": response_id,
        "model": model,
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                "role": "assistant",
                "content": "".join(content) or None,
                "tool_calls": [calls[index] for index in sorted(calls)],
            },
        }],
        "usage": usage,
        "diagnostic": diagnostic_receipt,
    }


def _receipt(request: StageARequest, response: dict[str, Any], expected_model: str) -> dict[str, Any]:
    response_id = response.get("id")
    if not isinstance(response_id, str) or not response_id:
        raise ProviderResponseInvalid("provider response lacks an id")
    if response.get("model") != expected_model:
        raise ProviderResponseInvalid("provider reported an unexpected model")
    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise ProviderResponseInvalid("provider response lacks usage receipt")
    counters = {}
    for source, target in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        value = usage.get(source)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProviderResponseInvalid("provider token usage is invalid")
        counters[target] = value
    if counters["input_tokens"] > MAX_INPUT_TOKENS or counters["output_tokens"] > MAX_OUTPUT_TOKENS:
        raise ProviderResponseInvalid("provider token usage exceeds the authorized per-request ceiling")
    return {
        "run_id": request.run_id,
        "round": request.round,
        "response_id_sha256": hashlib.sha256(response_id.encode()).hexdigest(),
        "reported_model": expected_model,
        "usage": counters,
    }


class ChatCompletionsTransport:
    """Four-call, zero-retry Stage A adapter over standard chat completions."""

    def __init__(self, *, opener: Callable[..., Any] | None = None,
                 sdk_client_factory=None, ledger: PersistentRunLedger | None = None,
                 reasoning: bool | None = None) -> None:
        self.model = MODEL
        self.reasoning = reasoning
        self._opener = opener
        self._sdk_client_factory = sdk_client_factory
        self.ledger = ledger or PersistentRunLedger()
        self._messages: dict[str, list[dict[str, Any]]] = {}
        self._call_ids: dict[str, list[str]] = {}
        self._calls = 0
        self.receipts: list[dict[str, Any]] = []

    def __call__(self, request: StageARequest) -> dict[str, Any]:
        if request.retry or request.model != self.model or request.max_output_tokens != MAX_OUTPUT_TOKENS:
            raise StageAProtocolError("request is outside the configured chat boundary")
        if self._calls >= 4:
            raise StageAProtocolError("Stage A provider request budget exceeded")
        messages = self._first_messages(request) if request.round == 1 else self._second_messages(request)
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.reasoning is not None:
            payload["reasoning"] = {"enabled": self.reasoning}
        payload["tools"] = _chat_tools()
        if request.round == 1:
            payload.update({"tool_choice": "required", "parallel_tool_calls": True})
        else:
            payload["tool_choice"] = "none"
        token = _token().decode("ascii")
        ordinal = self.ledger.admit(request.run_id, request.round)
        self._calls += 1
        try:
            if self._opener is None:
                response = _sdk_chat_response(
                    payload, token, client_factory=self._sdk_client_factory
                )
            else:
                http_request = urllib.request.Request(
                    API_URL,
                    data=json.dumps(payload, separators=(",", ":")).encode(),
                    headers={"Authorization": "Bearer " + token, "Content-Type": "application/json",
                             "Accept": "text/event-stream", "User-Agent": CLIENT_USER_AGENT},
                    method="POST",
                )
                with self._opener(http_request, timeout=900) as raw:
                    response = _chat_response(raw)
            receipt = _receipt(request, response, self.model)
            choices = response.get("choices")
            if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
                raise ProviderResponseInvalid("provider chat choices are invalid")
            choice = choices[0]
            message = choice["message"]
            if not isinstance(message, dict):
                raise ProviderResponseInvalid("provider chat message is invalid")
            if choice.get("finish_reason") == "length":
                raise ProviderTerminalFailure("provider exhausted the output allowance", kind="incomplete", response=response)
            if request.round == 1:
                tool_calls = message.get("tool_calls")
                if tool_calls is None:
                    tool_calls = []
                if not isinstance(tool_calls, list):
                    raise ProviderResponseInvalid("provider tool calls are invalid")
                calls = []
                ids = []
                for item in tool_calls:
                    if not isinstance(item, dict):
                        raise ProviderResponseInvalid("provider tool call is invalid")
                    call_id = item.get("id")
                    function = item.get("function")
                    if not isinstance(function, dict):
                        raise ProviderResponseInvalid("provider tool-call function is invalid")
                    if not isinstance(call_id, str) or not call_id or call_id in ids:
                        raise ProviderResponseInvalid("provider function call has an invalid id")
                    arguments = json.loads(function.get("arguments", ""))
                    if not isinstance(arguments, dict):
                        raise ProviderResponseInvalid("provider function arguments are not an object")
                    ids.append(call_id)
                    calls.append({"name": function.get("name"), "arguments": arguments})
                self._messages[request.run_id] = messages + [message]
                self._call_ids[request.run_id] = ids
                result = {"reported_model": self.model, "response_id_sha256": receipt["response_id_sha256"], "tool_calls": calls}
            else:
                text = message.get("content")
                if not isinstance(text, str):
                    raise ProviderResponseInvalid("provider final response lacks text")
                result = {"reported_model": self.model, "response_id_sha256": receipt["response_id_sha256"], "audit": json.loads(text)}
        except ProviderTerminalFailure as exc:
            failure_receipt = (
                _receipt(request, exc.response, self.model)
                if exc.response is not None
                else getattr(exc, "diagnostic_receipt", None)
            )
            self.ledger.outcome(
                ordinal,
                status="provider_incomplete" if exc.kind == "incomplete" else "provider_failed",
                receipt=failure_receipt,
            )
            raise
        except ProviderStreamIncomplete as exc:
            self.ledger.outcome(
                ordinal,
                status="indeterminate",
                receipt=getattr(exc, "diagnostic_receipt", None),
            )
            raise
        except (ProviderResponseInvalid, StageAProtocolError, json.JSONDecodeError, KeyError, TypeError):
            self.ledger.outcome(ordinal, status="response_invalid")
            raise
        except Exception:
            self.ledger.outcome(ordinal, status="indeterminate")
            raise
        self.receipts.append(receipt)
        self.ledger.outcome(ordinal, status="received", receipt=receipt)
        return result

    @staticmethod
    def _first_messages(request: StageARequest) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": "This is a synthetic continuity evaluation. Use only supplied inert functions. Make all four exact-hash edits and request all three checks. Do not explain."},
            {"role": "user", "content": request.input["trace"] + "\nFINAL INSTRUCTION\n" + json.dumps(request.input["instruction"], separators=(",", ":"))},
        ]

    def _second_messages(self, request: StageARequest) -> list[dict[str, Any]]:
        messages = list(self._messages.get(request.run_id, []))
        ids = self._call_ids.get(request.run_id)
        results = request.input.get("tool_results")
        if not messages or ids is None or not isinstance(results, list) or len(ids) != len(results):
            raise StageAProtocolError("second round has no matching chat predecessor")
        messages.extend({"role": "tool", "tool_call_id": call_id,
                         "content": json.dumps(result, separators=(",", ":"))}
                        for call_id, result in zip(ids, results, strict=True))
        messages.append({"role": "user", "content": "Return only the required Stage A audit JSON with every named record, tombstone, and scoped key."})
        return messages

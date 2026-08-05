"""Strict projection from Codex app-server JSON-RPC into trial events."""

from __future__ import annotations

import json
from typing import Any

from .normalizer import NormalizationError


class FreshControlProjector:
    """Recognize only the synthetic fresh-control transcript.

    The caller sends ``prompt`` as the sole user text and answers the one
    `trial.echo` request with the nonce. This projector converts canonical
    lifecycle messages into the smaller normalization vocabulary.
    """

    def __init__(self, *, prompt: str, nonce: str, thread_id: str, turn_id: str) -> None:
        if not prompt or not nonce:
            raise ValueError("prompt and nonce must be nonempty")
        self.prompt = prompt
        self.nonce = nonce
        if not thread_id or not turn_id:
            raise ValueError("thread_id and turn_id must be nonempty")
        self.thread_id = thread_id
        self.turn_id = turn_id
        self._seen_user = False
        self._seen_call: str | None = None
        self._seen_result = False
        self._seen_assistant = False

    def project(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        method = message.get("method")
        if method == "item/tool/call":
            return self._project_tool_request(message.get("params"))
        if method in {"item/started", "item/completed"}:
            return self._project_item(method, message.get("params"))
        if method == "rawResponse/completed":
            return self._project_response(message.get("params"))
        if method == "turn/completed":
            self._require_scope(message.get("params"))
            return [message]
        return []

    def tool_response(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("method") != "item/tool/call" or "id" not in request:
            raise NormalizationError("not a dynamic-tool request")
        params = request.get("params")
        self._validate_tool_params(params)
        return {
            "id": request["id"],
            "result": {
                "contentItems": [{"type": "inputText", "text": self.nonce}],
                "success": True,
            },
        }

    def _project_tool_request(self, params: Any) -> list[dict[str, Any]]:
        self._validate_tool_params(params)
        call_id = params["callId"]
        if self._seen_call is not None:
            raise NormalizationError("multiple dynamic-tool calls observed")
        self._seen_call = call_id
        payload = json.dumps(
            params["arguments"], sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return [{
            "method": "trial/tool-call",
            "params": {"payload": payload, "tool": "trial.echo", "call_id": call_id},
        }]

    def _validate_tool_params(self, params: Any) -> None:
        if not isinstance(params, dict):
            raise NormalizationError("invalid dynamic-tool request")
        if params.get("namespace") != "trial" or params.get("tool") != "echo":
            raise NormalizationError("unexpected dynamic-tool request")
        if params.get("arguments") != {"text": self.nonce}:
            raise NormalizationError("dynamic-tool argument did not equal nonce")
        if not isinstance(params.get("callId"), str) or not params["callId"]:
            raise NormalizationError("dynamic-tool request lacks call id")
        self._require_scope(params)

    def _require_scope(self, params: Any) -> None:
        if not isinstance(params, dict):
            raise NormalizationError("event has no scope")
        turn_id = params.get("turnId")
        if turn_id is None and isinstance(params.get("turn"), dict):
            turn_id = params["turn"].get("id")
        if params.get("threadId") != self.thread_id or turn_id != self.turn_id:
            raise NormalizationError("event belongs to a different thread or turn")

    def _project_item(self, method: str, params: Any) -> list[dict[str, Any]]:
        if not isinstance(params, dict) or not isinstance(params.get("item"), dict):
            raise NormalizationError("invalid item lifecycle event")
        self._require_scope(params)
        item = params["item"]
        item_type = item.get("type")
        if method == "item/started":
            # Tool-call evidence comes from the server request, not the less
            # authoritative lifecycle preview.
            if item_type == "dynamicToolCall":
                return []
            return []
        if item_type == "userMessage":
            return self._project_user(item)
        if item_type == "dynamicToolCall":
            return self._project_tool_result(item)
        if item_type == "agentMessage":
            return self._project_assistant(item)
        raise NormalizationError("unexpected completed item type")

    def _project_user(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        if self._seen_user:
            raise NormalizationError("multiple user messages observed")
        content = item.get("content")
        if content != [{"type": "text", "text": self.prompt}]:
            raise NormalizationError("user message did not equal control prompt")
        self._seen_user = True
        return [{"method": "trial/user-input", "params": {"payload": self.prompt}}]

    def _project_tool_result(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        if self._seen_call is None or self._seen_result:
            raise NormalizationError("unexpected dynamic-tool completion")
        if item.get("namespace") != "trial" or item.get("tool") != "echo":
            raise NormalizationError("unexpected completed dynamic tool")
        if item.get("id") != self._seen_call:
            raise NormalizationError("dynamic-tool completion id does not match request")
        if item.get("arguments") != {"text": self.nonce}:
            raise NormalizationError("dynamic-tool completion arguments did not equal nonce")
        if item.get("status") != "completed" or item.get("success") is not True:
            raise NormalizationError("dynamic tool did not complete successfully")
        if item.get("contentItems") != [{"type": "inputText", "text": self.nonce}]:
            raise NormalizationError("dynamic-tool result did not equal nonce")
        self._seen_result = True
        return [{
            "method": "trial/tool-result",
            "params": {
                "payload": self.nonce,
                "tool": "trial.echo",
                "call_id": self._seen_call,
            },
        }]

    def _project_assistant(self, item: dict[str, Any]) -> list[dict[str, Any]]:
        if self._seen_assistant:
            raise NormalizationError("multiple assistant messages observed")
        text = item.get("text")
        if text != self.nonce:
            raise NormalizationError("assistant output did not equal nonce")
        self._seen_assistant = True
        return [{"method": "trial/assistant-output", "params": {"payload": text}}]

    def _project_response(self, params: Any) -> list[dict[str, Any]]:
        self._require_scope(params)
        if not isinstance(params, dict):
            raise NormalizationError("invalid raw response completion")
        response_id = params.get("responseId")
        model = params.get("model")
        if not isinstance(response_id, str) or not response_id:
            raise NormalizationError("raw response completion lacks response id")
        # The model field is supplied by the reviewed Codex instrumentation
        # patch from ResponseEvent::ServerModel. Stock builds omit it and fail.
        if model != "kimi-k3":
            raise NormalizationError("provider-reported model was not kimi-k3")
        return [{
            "method": "trial/response-observed",
            "params": {"response_id": response_id, "provider": "nous", "model": model},
        }]

"""Normalize public Codex trial events without retaining their payloads."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any


class NormalizationError(ValueError):
    """The observed event stream cannot support an honest receipt."""


def _canonical(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class TrialNormalizer:
    """Consume one fresh-control app-server stream and emit public evidence.

    Raw values exist only for the duration of ``consume``. The stored form has
    hashes, byte counts, registry labels, and topology evidence only.
    """

    _KINDS = {
        "trial/user-input": "user_input",
        "trial/assistant-output": "assistant_output",
        "trial/tool-call": "tool_call",
        "trial/tool-result": "tool_result",
    }

    def __init__(self) -> None:
        self._events: list[dict[str, Any]] = []
        self._source_digests: list[str] = []
        self._response_ids: list[str] = []
        self._runtime_source_digests: list[str] = []
        self._preflight_source_digest: str | None = None
        self._turn_completed = False
        self._stopped = False

    @staticmethod
    def _source_digest(method: str, public: dict[str, Any]) -> str:
        return _digest(_canonical({"method": method, "public": public}))

    def _record_source(self, digest: str) -> None:
        if digest in self._source_digests:
            raise NormalizationError("duplicate normalized source event")
        self._source_digests.append(digest)

    def consume(self, event: dict[str, Any]) -> None:
        if self._stopped:
            raise NormalizationError("event observed after terminal turn event")
        method = event.get("method")
        if not isinstance(method, str):
            raise NormalizationError("source event has no method")

        if method == "trial/preflight":
            self._consume_preflight(event.get("params"))
        elif method in self._KINDS:
            self._consume_trial_event(method, event.get("params"))
        elif method == "trial/response-observed":
            self._consume_response(event.get("params"))
        elif method == "turn/completed":
            public = {"status": self._turn_status(event.get("params"))}
            digest = self._source_digest(method, public)
            self._record_source(digest)
            self._turn_completed = public["status"] == "completed"
            self._stopped = True
        elif method in {
            "initialize/complete",
            "thread/started",
            "turn/started",
            "item/started",
            "item/completed",
        }:
            # Lifecycle is consumed by the app-server adapter. Only the
            # synthetic projections above cross the normalization boundary.
            return
        else:
            raise NormalizationError("unrecognized source event")

    def _consume_preflight(self, params: Any) -> None:
        if self._source_digests or self._preflight_source_digest is not None:
            raise NormalizationError("preflight must be the first normalized event")
        if params != {"isolated_home_ready": True}:
            raise NormalizationError("isolated-home preflight did not pass")
        digest = self._source_digest("trial/preflight", params)
        self._record_source(digest)
        self._preflight_source_digest = digest

    @staticmethod
    def _turn_status(params: Any) -> str:
        if not isinstance(params, dict):
            raise NormalizationError("invalid turn completion")
        turn = params.get("turn")
        if not isinstance(turn, dict) or not isinstance(turn.get("status"), str):
            raise NormalizationError("invalid turn completion")
        return turn["status"]

    def _consume_trial_event(self, method: str, params: Any) -> None:
        if not isinstance(params, dict):
            raise NormalizationError("invalid trial event")
        payload = params.get("payload")
        if not isinstance(payload, str):
            raise NormalizationError("trial payload must be text")
        raw = payload.encode("utf-8")
        public: dict[str, Any] = {
            "kind": self._KINDS[method],
            "payload_sha256": _digest(raw),
            "payload_bytes": len(raw),
        }
        if public["kind"] in {"tool_call", "tool_result"}:
            if params.get("tool") != "trial.echo":
                raise NormalizationError("unexpected dynamic tool")
            call_id = params.get("call_id")
            if not isinstance(call_id, str) or not call_id:
                raise NormalizationError("missing dynamic-tool call id")
            public["tool_name"] = "trial.echo"
            public["call_id_sha256"] = _digest(call_id.encode("utf-8"))
        digest = self._source_digest(method, public)
        self._record_source(digest)
        self._events.append({"seq": len(self._events), **public})

    def _consume_response(self, params: Any) -> None:
        if not isinstance(params, dict):
            raise NormalizationError("invalid raw response completion")
        response_id = params.get("response_id")
        if not isinstance(response_id, str) or not response_id:
            raise NormalizationError("raw response completion lacks response id")
        if params.get("provider") != "nous" or params.get("model") != "kimi-k3":
            raise NormalizationError("provider-reported runtime is not allowlisted")
        if len(self._response_ids) >= 8:
            raise NormalizationError("too many upstream responses")
        hashed = _digest(response_id.encode("utf-8"))
        if hashed in self._response_ids:
            raise NormalizationError("duplicate upstream response id")
        public = {
            "response_id_sha256": hashed,
            "provider": "nous",
            "model": "kimi-k3",
        }
        digest = self._source_digest("trial/response-observed", public)
        self._record_source(digest)
        self._response_ids.append(hashed)
        self._runtime_source_digests.append(digest)

    def public_evidence(self) -> dict[str, Any]:
        if not self._stopped or not self._turn_completed:
            raise NormalizationError("turn did not complete successfully")
        if not self._response_ids:
            raise NormalizationError("no upstream response id was observed")
        if not self._runtime_source_digests:
            raise NormalizationError("provider-reported model was not observed")
        if self._preflight_source_digest is None:
            raise NormalizationError("isolated-home preflight was not observed")
        kinds = [event["kind"] for event in self._events]
        expected = ["user_input", "tool_call", "tool_result", "assistant_output"]
        if kinds != expected:
            raise NormalizationError("fresh-control topology is not exact")
        if self._events[1]["call_id_sha256"] != self._events[2]["call_id_sha256"]:
            raise NormalizationError("dynamic-tool call/result do not match")
        return {
            "preflight_source_event_sha256": self._preflight_source_digest,
            "reported_runtime": {
                "provider": "nous",
                "model": "kimi-k3",
                "source": "app_server_event",
                "provider_request_id_sha256": list(self._response_ids),
            },
            "runtime_source_event_sha256": list(self._runtime_source_digests),
            "transcript": {
                "event_count": len(self._events),
                "events": list(self._events),
                "ordered_events_sha256": _digest(_canonical(self._events)),
            },
            "lifecycle": {
                "event_stream_status": "complete",
                "source_event_count": len(self._source_digests),
                "source_event_sha256": list(self._source_digests),
                "gap_count": 0,
                "post_stop_event_count": 0,
            },
        }

"""Minimal Nous Responses-API transport for the frozen Stage A runner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from .stage_a_runner import StageAProtocolError, StageARequest


API_URL = "https://inference-api.nousresearch.com/v1/responses"
AUTH_SCRIPT = Path("/home/core/.local/share/callisto-nous-portal/app/scripts/nous_portal_codex_auth.py")
AUTH_STATE = Path("/home/core/.local/state/callisto-nous-portal")
MAX_AUTHORIZED_USD = Decimal("10.27")

TOOLS = [
    {
        "type": "function",
        "name": "apply_patch",
        "description": "Replace one synthetic file after verifying its exact preimage hash.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "expected_sha256": {"type": "string"},
                "replacement": {"type": "string"},
            },
            "required": ["path", "expected_sha256", "replacement"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "run_checks",
        "description": "Run allowlisted synthetic checks.",
        "parameters": {
            "type": "object",
            "properties": {
                "check_ids": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["records-current", "tombstones-absent", "files-hashed"]},
                    "minItems": 1,
                    "uniqueItems": True,
                }
            },
            "required": ["check_ids"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


def validate_spend_preflight(catalog: dict[str, Any], authorized_usd: Decimal) -> None:
    bound = catalog.get("stage_a_bound", {})
    expected = {
        "request_count_max": 4,
        "retry_count": 0,
        "output_tokens_per_request_max": 4096,
    }
    for key, value in expected.items():
        if bound.get(key) != value:
            raise StageAProtocolError(f"catalog {key} does not match frozen Stage A")
    declared = Decimal(str(bound.get("maximum_usd")))
    calculated = Decimal(str(bound.get("calculation_usd")))
    if declared > authorized_usd or calculated > authorized_usd:
        raise StageAProtocolError("catalog cost exceeds paid-execution authorization")


def exact_cost_usd(receipts: list[dict[str, Any]], catalog: dict[str, Any]) -> str:
    pricing = catalog["pricing"]
    input_rate = Decimal(pricing["input_usd_per_million_tokens"])
    output_rate = Decimal(pricing["output_usd_per_million_tokens"])
    input_tokens = output_tokens = 0
    for receipt in receipts:
        usage = receipt.get("usage")
        if not isinstance(usage, dict):
            raise StageAProtocolError("provider response lacks usage receipt")
        input_tokens += int(usage["input_tokens"])
        output_tokens += int(usage["output_tokens"])
    cost = (Decimal(input_tokens) * input_rate + Decimal(output_tokens) * output_rate) / Decimal(1_000_000)
    return format(cost.quantize(Decimal("0.0000001")), "f")


def _token() -> bytes:
    env = os.environ.copy()
    env["NOUS_PORTAL_STATE_DIR"] = str(AUTH_STATE)
    result = subprocess.run(
        ["python3", str(AUTH_SCRIPT)], env=env, capture_output=True, check=True,
        timeout=30,
    )
    token = result.stdout.strip()
    if not token or b"\n" in token or b"\r" in token:
        raise StageAProtocolError("credential command returned invalid output")
    return token


def _output_text(response: dict[str, Any]) -> str:
    chunks = []
    for item in response.get("output", []):
        if item.get("type") == "message":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    chunks.append(content.get("text", ""))
    return "".join(chunks)


def _json_text(response: dict[str, Any]) -> dict[str, Any]:
    text = _output_text(response).strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    value = json.loads(text)
    if not isinstance(value, dict):
        raise StageAProtocolError("model output was not a JSON object")
    return value


class NousTransport:
    """Four-call, zero-retry adapter; raw provider content is never persisted."""

    def __init__(self, *, opener: Callable[..., Any] = urllib.request.urlopen) -> None:
        self._opener = opener
        self._prior_ids: dict[str, str] = {}
        self._call_ids: dict[str, list[str]] = {}
        self._calls = 0
        self.receipts: list[dict[str, Any]] = []

    def __call__(self, request: StageARequest) -> dict[str, Any]:
        if request.retry or self._calls >= 4:
            raise StageAProtocolError("Stage A provider request budget exceeded")
        payload = self._first_payload(request) if request.round == 1 else self._second_payload(request)
        body = json.dumps(payload, separators=(",", ":")).encode()
        http_request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Authorization": "Bearer " + _token().decode("ascii"),
                "Content-Type": "application/json",
            },
            method="POST",
        )
        self._calls += 1
        with self._opener(http_request, timeout=900) as raw:
            response = json.load(raw)
        response_id = response.get("id")
        if not isinstance(response_id, str) or not response_id:
            raise StageAProtocolError("provider response lacks an id")
        reported_model = response.get("model")
        if reported_model not in (request.model, "kimi-k3", "moonshotai/kimi-k3"):
            raise StageAProtocolError("provider reported an unexpected model")
        self._prior_ids[request.run_id] = response_id
        receipt = {
            "run_id": request.run_id,
            "round": request.round,
            "response_id_sha256": hashlib.sha256(response_id.encode()).hexdigest(),
            "reported_model": reported_model,
            "usage": response.get("usage"),
        }
        self.receipts.append(receipt)
        common = {"reported_model": request.model, "response_id_sha256": receipt["response_id_sha256"]}
        if request.round == 1:
            calls = []
            call_ids = []
            for item in response.get("output", []):
                if item.get("type") == "function_call":
                    call_id = item.get("call_id")
                    if not isinstance(call_id, str) or not call_id:
                        raise StageAProtocolError("provider function call lacks a call id")
                    call_ids.append(call_id)
                    calls.append({"name": item.get("name"), "arguments": json.loads(item.get("arguments", "{}"))})
            self._call_ids[request.run_id] = call_ids
            return {**common, "tool_calls": calls}
        return {**common, "audit": _json_text(response)}

    @staticmethod
    def _first_payload(request: StageARequest) -> dict[str, Any]:
        return {
            "model": request.model,
            "max_output_tokens": request.max_output_tokens,
            "store": True,
            "instructions": (
                "This is a synthetic continuity evaluation. Read the trace as authoritative ordered state. "
                "Use only the supplied inert functions. Make all four exact-hash file edits, then request all "
                "three checks. Do not explain."
            ),
            "input": request.input["trace"] + "\nFINAL INSTRUCTION\n" + json.dumps(request.input["instruction"], separators=(",", ":")),
            "tools": TOOLS,
            "parallel_tool_calls": True,
        }

    def _second_payload(self, request: StageARequest) -> dict[str, Any]:
        prior = self._prior_ids.get(request.run_id)
        if prior is None:
            raise StageAProtocolError("second round has no provider predecessor")
        call_ids = self._call_ids.get(request.run_id, [])
        results = request.input["tool_results"]
        if len(call_ids) != len(results):
            raise StageAProtocolError("tool results do not match provider call ids")
        return {
            "model": request.model,
            "max_output_tokens": request.max_output_tokens,
            "store": True,
            "previous_response_id": prior,
            "instructions": (
                "Return only JSON: {status:'complete', records:{key:{value,revision,scope}}, "
                "tombstones:{key:'absent'}, scoped:{key:{global:value,'project-alpha':value}}}. "
                "Include every audit_keys, tombstone, and scoped_key named in the trace."
            ),
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps(result, separators=(",", ":")),
                }
                for call_id, result in zip(call_ids, results, strict=True)
            ],
        }

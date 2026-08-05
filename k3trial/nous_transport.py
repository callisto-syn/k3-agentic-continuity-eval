"""Minimal Nous Responses-API transport for the frozen Stage A runner."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import urllib.request
import fcntl
import tempfile
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .cost import compute_stage_a_maximum, validate_stage_a_bound
from .stage_a_runner import StageAProtocolError, StageARequest


API_URL = "https://inference-api.nousresearch.com/v1/responses"
AUTH_SCRIPT = Path("/home/core/.local/share/callisto-nous-portal/app/scripts/nous_portal_codex_auth.py")
AUTH_STATE = Path("/home/core/.local/state/callisto-nous-portal")
MAX_AUTHORIZED_USD = Decimal("10.27")
MODEL = "moonshotai/kimi-k3"
MAX_INPUT_TOKENS = 1_048_576
MAX_OUTPUT_TOKENS = 4096
CLIENT_USER_AGENT = "Hermes-Agent/1.0"
MAX_PROVIDER_BYTES = 8 * 1024 * 1024
MAX_EVENT_BYTES = 2 * 1024 * 1024
EXPECTED_REQUESTS = (
    ("stage-a-10", 1),
    ("stage-a-10", 2),
    ("stage-a-90", 1),
    ("stage-a-90", 2),
)
DEFAULT_LEDGER = Path("/home/core/.local/state/callisto-k3-stage-a/execution-ledger.json")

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


class ProviderResponseInvalid(StageAProtocolError):
    """The provider returned bytes, but they do not form a valid response."""


class ProviderTerminalFailure(StageAProtocolError):
    """The provider explicitly reported a terminal failure."""

    def __init__(self, message: str, *, kind: str, response: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.response = response


class ProviderStreamIncomplete(StageAProtocolError):
    """The transport ended without a terminal provider event."""


def validate_spend_preflight(catalog: dict[str, Any], authorized_usd: Decimal) -> None:
    try:
        validate_stage_a_bound(catalog)
    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
        raise StageAProtocolError("catalog spend bound is invalid") from exc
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
    calculated = compute_stage_a_maximum(catalog)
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


def validate_postflight(
    receipts: list[dict[str, Any]], ledger: dict[str, Any], catalog: dict[str, Any]
) -> str:
    if len(receipts) != 4 or len(ledger.get("requests", [])) != 4:
        raise StageAProtocolError("Stage A postflight requires exactly four receipts")
    for expected, receipt, entry in zip(EXPECTED_REQUESTS, receipts, ledger["requests"], strict=True):
        if (receipt.get("run_id"), receipt.get("round")) != expected:
            raise StageAProtocolError("provider receipts are out of order")
        if entry.get("status") != "received":
            raise StageAProtocolError("execution ledger contains a non-received request")
        usage = receipt.get("usage")
        if not isinstance(usage, dict):
            raise StageAProtocolError("provider response lacks usage receipt")
        for key in ("input_tokens", "output_tokens"):
            value = usage.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StageAProtocolError("provider token usage is invalid")
        if usage["output_tokens"] > MAX_OUTPUT_TOKENS:
            raise StageAProtocolError("provider exceeded the output-token ceiling")
    cost = exact_cost_usd(receipts, catalog)
    if Decimal(cost) > MAX_AUTHORIZED_USD:
        raise StageAProtocolError("provider usage exceeded the authorized spend ceiling")
    return cost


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


class PersistentRunLedger:
    """Crash-honest admission ledger for the single authorized Stage A run."""

    def __init__(self, path: Path = DEFAULT_LEDGER, *, expected_requests=EXPECTED_REQUESTS,
                 authorization_ceiling_usd: str = "10.27") -> None:
        self.path = path
        self.lock_path = path.with_suffix(path.suffix + ".lock")
        self.expected_requests = tuple(expected_requests)
        self.authorization_ceiling_usd = authorization_ceiling_usd

    def admit(self, run_id: str, round_number: int) -> int:
        with self._locked() as ledger:
            ordinal = len(ledger["requests"]) + 1
            expected = self.expected_requests[ordinal - 1] if ordinal <= len(self.expected_requests) else None
            if expected != (run_id, round_number):
                raise StageAProtocolError("request does not match the next authorized Stage A ordinal")
            ledger["requests"].append({
                "ordinal": ordinal,
                "run_id": run_id,
                "round": round_number,
                "admitted_at": datetime.now(timezone.utc).isoformat(),
                "status": "admitted",
            })
            self._write(ledger)
            return ordinal

    def outcome(self, ordinal: int, *, status: str, receipt: dict[str, Any] | None = None) -> None:
        with self._locked() as ledger:
            requests = ledger["requests"]
            if ordinal < 1 or ordinal > len(requests):
                raise StageAProtocolError("outcome ordinal is not admitted")
            entry = requests[ordinal - 1]
            if entry["status"] != "admitted":
                raise StageAProtocolError("request outcome was already recorded")
            entry["status"] = status
            entry["finished_at"] = datetime.now(timezone.utc).isoformat()
            if receipt is not None:
                entry["receipt"] = receipt
            self._write(ledger)

    def snapshot(self) -> dict[str, Any]:
        with self._locked() as ledger:
            return json.loads(json.dumps(ledger))

    class _Lock:
        def __init__(self, owner: "PersistentRunLedger") -> None:
            self.owner = owner
            self.handle: Any = None
            self.ledger: dict[str, Any] | None = None

        def __enter__(self) -> dict[str, Any]:
            self.owner.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            self.handle = self.owner.lock_path.open("a+")
            os.chmod(self.owner.lock_path, 0o600)
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX)
            if self.owner.path.exists():
                value = json.loads(self.owner.path.read_text())
            else:
                value = {
                    "schema": 1,
                    "authorization_ceiling_usd": self.owner.authorization_ceiling_usd,
                    "requests": [],
                }
            if not isinstance(value, dict) or not isinstance(value.get("requests"), list):
                raise StageAProtocolError("execution ledger is malformed")
            if value.get("authorization_ceiling_usd") != self.owner.authorization_ceiling_usd:
                raise StageAProtocolError("execution ledger authorization ceiling is invalid")
            self.ledger = value
            return value

        def __exit__(self, *_: Any) -> None:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            self.handle.close()

    def _locked(self) -> "PersistentRunLedger._Lock":
        return self._Lock(self)

    def _write(self, value: dict[str, Any]) -> None:
        fd, name = tempfile.mkstemp(prefix=self.path.name + ".", dir=self.path.parent)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w") as handle:
                json.dump(value, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            if os.path.exists(name):
                os.unlink(name)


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


def _provider_response(raw: Any) -> dict[str, Any]:
    """Return a terminal Responses object from JSON or an SSE stream."""
    first = raw.readline(MAX_EVENT_BYTES + 1)
    if not isinstance(first, bytes):
        raise ProviderResponseInvalid("provider response body is not bytes")
    if len(first) > MAX_EVENT_BYTES:
        raise ProviderResponseInvalid("provider response event exceeds byte ceiling")
    total = len(first)
    if first.lstrip().startswith(b"{"):
        rest = raw.read(MAX_PROVIDER_BYTES - total + 1)
        if not isinstance(rest, bytes) or total + len(rest) > MAX_PROVIDER_BYTES:
            raise ProviderResponseInvalid("provider response exceeds byte ceiling")
        try:
            value = json.loads(first + rest)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ProviderResponseInvalid("provider response is malformed JSON") from exc
        if not isinstance(value, dict):
            raise ProviderResponseInvalid("provider response is not an object")
        return value

    lines = [first]
    completed: dict[str, Any] | None = None
    while lines:
        line = lines.pop()
        line = line.strip()
        if line and not line.startswith(b":") and line.startswith(b"data:"):
            payload = line[5:].strip()
            if payload == b"[DONE]":
                break
            try:
                event = json.loads(payload)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ProviderResponseInvalid("provider stream event is malformed JSON") from exc
            if not isinstance(event, dict):
                raise ProviderResponseInvalid("provider stream event is not an object")
            event_type = event.get("type")
            if event_type in ("response.failed", "response.incomplete", "error"):
                response = event.get("response")
                if response is not None and not isinstance(response, dict):
                    raise ProviderResponseInvalid("provider terminal response is not an object")
                kind = "incomplete" if event_type == "response.incomplete" else "failed"
                raise ProviderTerminalFailure(
                    "provider stream reported terminal failure", kind=kind, response=response
                )
            if event.get("type") == "response.completed":
                response = event.get("response")
                if completed is not None or not isinstance(response, dict):
                    raise ProviderResponseInvalid("provider stream has invalid completion")
                completed = response
        next_line = raw.readline(MAX_EVENT_BYTES + 1)
        if not isinstance(next_line, bytes):
            raise ProviderResponseInvalid("provider response body is not bytes")
        if not next_line:
            break
        total += len(next_line)
        if len(next_line) > MAX_EVENT_BYTES or total > MAX_PROVIDER_BYTES:
            raise ProviderResponseInvalid("provider stream exceeds byte ceiling")
        lines.append(next_line)
    if completed is None:
        raise ProviderStreamIncomplete("provider stream ended before response.completed")
    return completed


def _provider_receipt(
    request: StageARequest, response: dict[str, Any], *, usage_required: bool = True
) -> dict[str, Any]:
    response_id = response.get("id")
    if not isinstance(response_id, str) or not response_id:
        raise ProviderResponseInvalid("provider response lacks an id")
    reported_model = response.get("model")
    if reported_model not in (MODEL, "kimi-k3"):
        raise ProviderResponseInvalid("provider reported an unexpected model")
    raw_usage = response.get("usage")
    usage = None
    if raw_usage is not None:
        if not isinstance(raw_usage, dict):
            raise ProviderResponseInvalid("provider usage is not an object")
        usage = {}
        for key in ("input_tokens", "output_tokens"):
            value = raw_usage.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ProviderResponseInvalid("provider token usage is invalid")
            usage[key] = value
        if usage["input_tokens"] > MAX_INPUT_TOKENS or usage["output_tokens"] > MAX_OUTPUT_TOKENS:
            raise ProviderResponseInvalid("provider token usage exceeds the authorized per-request ceiling")
    elif usage_required:
        raise ProviderResponseInvalid("provider response lacks usage receipt")
    receipt = {
        "run_id": request.run_id,
        "round": request.round,
        "response_id_sha256": hashlib.sha256(response_id.encode()).hexdigest(),
        "reported_model": reported_model,
    }
    if usage is not None:
        receipt["usage"] = usage
    return receipt


class NousTransport:
    """Four-call, zero-retry adapter; raw provider content is never persisted."""

    def __init__(
        self,
        *,
        opener: Callable[..., Any] = urllib.request.urlopen,
        ledger: PersistentRunLedger | None = None,
    ) -> None:
        self._opener = opener
        self.ledger = ledger or PersistentRunLedger()
        self._prior_ids: dict[str, str] = {}
        self._call_ids: dict[str, list[str]] = {}
        self._calls = 0
        self.receipts: list[dict[str, Any]] = []

    def __call__(self, request: StageARequest) -> dict[str, Any]:
        if (
            request.retry
            or request.model != MODEL
            or isinstance(request.max_output_tokens, bool)
            or request.max_output_tokens != MAX_OUTPUT_TOKENS
        ):
            raise StageAProtocolError("request is outside the authorized K3 boundary")
        if self._calls >= 4:
            raise StageAProtocolError("Stage A provider request budget exceeded")
        payload = self._first_payload(request) if request.round == 1 else self._second_payload(request)
        body = json.dumps(payload, separators=(",", ":")).encode()
        token = _token().decode("ascii")
        ordinal = self.ledger.admit(request.run_id, request.round)
        http_request = urllib.request.Request(
            API_URL,
            data=body,
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": CLIENT_USER_AGENT,
            },
            method="POST",
        )
        self._calls += 1
        try:
            with self._opener(http_request, timeout=900) as raw:
                response = _provider_response(raw)
        except ProviderTerminalFailure as exc:
            receipt = None
            if exc.response is not None:
                try:
                    receipt = _provider_receipt(request, exc.response, usage_required=False)
                except ProviderResponseInvalid:
                    self.ledger.outcome(ordinal, status="response_invalid")
                    raise
            status = "provider_incomplete" if exc.kind == "incomplete" else "provider_failed"
            self.ledger.outcome(ordinal, status=status, receipt=receipt)
            raise
        except ProviderResponseInvalid:
            self.ledger.outcome(ordinal, status="response_invalid")
            raise
        except Exception:
            self.ledger.outcome(ordinal, status="indeterminate")
            raise
        try:
            receipt = _provider_receipt(request, response)
        except Exception:
            self.ledger.outcome(ordinal, status="response_invalid")
            raise
        response_id = response["id"]
        common = {"reported_model": request.model, "response_id_sha256": receipt["response_id_sha256"]}
        try:
            if request.round == 1:
                calls = []
                call_ids = []
                for item in response.get("output", []):
                    if item.get("type") == "function_call":
                        call_id = item.get("call_id")
                        if not isinstance(call_id, str) or not call_id or call_id in call_ids:
                            raise StageAProtocolError("provider function call has an invalid call id")
                        arguments = json.loads(item.get("arguments", "{}"))
                        if not isinstance(arguments, dict):
                            raise StageAProtocolError("provider function arguments are not an object")
                        call_ids.append(call_id)
                        calls.append({"name": item.get("name"), "arguments": arguments})
                result = {**common, "tool_calls": calls}
            else:
                result = {**common, "audit": _json_text(response)}
        except Exception:
            self.receipts.append(receipt)
            self.ledger.outcome(ordinal, status="response_invalid", receipt=receipt)
            raise
        self._prior_ids[request.run_id] = response_id
        if request.round == 1:
            self._call_ids[request.run_id] = call_ids
        self.receipts.append(receipt)
        self.ledger.outcome(ordinal, status="received", receipt=receipt)
        return result

    @staticmethod
    def _first_payload(request: StageARequest) -> dict[str, Any]:
        return {
            "model": MODEL,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": True,
            "stream": True,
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
            "model": MODEL,
            "max_output_tokens": MAX_OUTPUT_TOKENS,
            "store": True,
            "stream": True,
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

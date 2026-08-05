"""Two-request, zero-retry diagnostic for the Nous/OpenRouter tool seam."""

from __future__ import annotations

import hashlib
import json
import os
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path

from .chat_transport import _sdk_chat_response
from .nous_transport import (
    PersistentRunLedger,
    ProviderResponseInvalid,
    ProviderStreamIncomplete,
    ProviderTerminalFailure,
    _token,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL = "deepseek/deepseek-v4-flash-0731"
MAX_TOKENS = 128
LEDGER = Path("/home/core/.local/state/callisto-k3-stage-a/deepseek-tool-diagnostic-ledger.json")
OUTPUT = ROOT / "artifacts" / "deepseek-tool-diagnostic-result.json"
AUTHORIZATION = Path("/opt/data/dione-seat/state/k3-deepseek-tool-diagnostic-authorization.json")
EXPECTED = (("deepseek-tool", 1), ("deepseek-tool", 2))
MAX_INPUT_TOKENS = 4_096
MAX_COST_USD = Decimal("0.01")
PROMPT_USD_PER_TOKEN = Decimal("0.00000009")
COMPLETION_USD_PER_TOKEN = Decimal("0.00000018")
TOOLS = [{
    "type": "function",
    "function": {
        "name": "echo_probe",
        "description": "Return the supplied inert diagnostic value.",
        "parameters": {
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
            "additionalProperties": False,
        },
        "strict": True,
    },
}]


def _validate_authorization(path: Path) -> None:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("DeepSeek diagnostic authorization is unavailable") from exc
    expected = {
        "authorized": True,
        "model": MODEL,
        "request_count": 2,
        "retry_count": 0,
        "output_tokens_per_request": MAX_TOKENS,
        "maximum_usd": str(MAX_COST_USD),
    }
    if any(value.get(key) != expected_value for key, expected_value in expected.items()):
        raise RuntimeError("DeepSeek diagnostic authorization is invalid")
    if not isinstance(value.get("source"), str) or not value["source"]:
        raise RuntimeError("DeepSeek diagnostic authorization lacks provenance")


def _call(payload: dict, *, ledger: PersistentRunLedger, round_number: int, validate) -> dict:
    token = _token().decode("ascii")
    ordinal = ledger.admit("deepseek-tool", round_number)
    try:
        response = _sdk_chat_response(payload, token)
        if response.get("model") != MODEL:
            raise ProviderResponseInvalid("diagnostic provider reported an unexpected model")
        usage = response.get("usage")
        if not isinstance(usage, dict):
            raise ProviderResponseInvalid("diagnostic response lacks usage")
        response_id = response.get("id")
        if not isinstance(response_id, str) or not response_id:
            raise ProviderResponseInvalid("diagnostic provider response lacks an id")
        receipt = {
            "round": round_number,
            "response_id_sha256": hashlib.sha256(response_id.encode()).hexdigest(),
            "reported_model": MODEL,
            "usage": {
                "input_tokens": usage.get("prompt_tokens"),
                "output_tokens": usage.get("completion_tokens"),
            },
            "stream": response["diagnostic"],
        }
        if not all(isinstance(value, int) and not isinstance(value, bool) and value >= 0
                   for value in receipt["usage"].values()):
            raise ProviderResponseInvalid("diagnostic usage counters are invalid")
        if (receipt["usage"]["input_tokens"] > MAX_INPUT_TOKENS
                or receipt["usage"]["output_tokens"] > MAX_TOKENS):
            raise ProviderResponseInvalid("diagnostic usage exceeds the authorized request ceiling")
        validate(response)
    except ProviderResponseInvalid:
        ledger.outcome(ordinal, status="response_invalid")
        raise
    except ProviderTerminalFailure as exc:
        ledger.outcome(
            ordinal,
            status="provider_failed",
            receipt=getattr(exc, "diagnostic_receipt", None),
        )
        raise
    except ProviderStreamIncomplete as exc:
        ledger.outcome(
            ordinal,
            status="indeterminate",
            receipt=getattr(exc, "diagnostic_receipt", None),
        )
        raise
    except Exception as exc:
        ledger.outcome(
            ordinal,
            status="indeterminate",
            receipt=getattr(exc, "diagnostic_receipt", None),
        )
        raise
    ledger.outcome(ordinal, status="received", receipt=receipt)
    return response


def _cost(receipts: list[dict]) -> str:
    prompt = sum(row["receipt"]["usage"]["input_tokens"] for row in receipts)
    completion = sum(row["receipt"]["usage"]["output_tokens"] for row in receipts)
    cost = prompt * PROMPT_USD_PER_TOKEN + completion * COMPLETION_USD_PER_TOKEN
    if cost > MAX_COST_USD:
        raise RuntimeError("DeepSeek diagnostic cost exceeds authorization")
    return format(cost.quantize(Decimal("0.00000001")), "f")


def _validate_first(response: dict) -> None:
    try:
        message = response["choices"][0]["message"]
        calls = message.get("tool_calls") or []
        if len(calls) != 1:
            raise ProviderResponseInvalid("diagnostic expected exactly one tool call")
        call = calls[0]
        if not isinstance(call.get("id"), str) or not call["id"]:
            raise ProviderResponseInvalid("diagnostic tool call lacks an id")
        arguments = json.loads(call["function"]["arguments"])
        if call["function"]["name"] != "echo_probe" or arguments != {"value": "K3_OK"}:
            raise ProviderResponseInvalid("diagnostic tool call did not match the inert probe")
    except (KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ProviderResponseInvalid("diagnostic tool call was malformed") from exc


def _validate_second(response: dict) -> None:
    try:
        content = response["choices"][0]["message"].get("content", "")
    except (KeyError, TypeError) as exc:
        raise ProviderResponseInvalid("diagnostic final response was malformed") from exc
    if not isinstance(content, str) or content.strip() != "K3_OK":
        raise ProviderResponseInvalid("diagnostic final text did not match K3_OK")


def run_diagnostic(*, output_path: Path = OUTPUT, ledger_path: Path = LEDGER,
                   authorization_path: Path = AUTHORIZATION) -> dict:
    if output_path.exists():
        raise RuntimeError("diagnostic output already exists; refusing replay")
    _validate_authorization(authorization_path)
    ledger = PersistentRunLedger(
        ledger_path,
        expected_requests=EXPECTED,
        authorization_ceiling_usd=str(MAX_COST_USD),
    )
    first_payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Call echo_probe with value K3_OK. Do not answer in prose."}],
        "tools": TOOLS,
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "reasoning": {"enabled": False},
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    first = _call(first_payload, ledger=ledger, round_number=1, validate=_validate_first)
    message = first["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if len(calls) != 1:
        raise ProviderResponseInvalid("diagnostic expected exactly one tool call")
    call = calls[0]
    arguments = json.loads(call["function"]["arguments"])
    if call["function"]["name"] != "echo_probe" or arguments != {"value": "K3_OK"}:
        raise ProviderResponseInvalid("diagnostic tool call did not match the inert probe")
    second_payload = {
        "model": MODEL,
        "messages": first_payload["messages"] + [message, {
            "role": "tool", "tool_call_id": call["id"],
            "content": json.dumps({"value": "K3_OK"}, separators=(",", ":")),
        }, {"role": "user", "content": "Reply exactly K3_OK."}],
        "tools": TOOLS,
        "tool_choice": "none",
        "reasoning": {"enabled": False},
        "max_tokens": MAX_TOKENS,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    _call(second_payload, ledger=ledger, round_number=2, validate=_validate_second)
    result = {
        "schema": 1,
        "executed_at": datetime.now(timezone.utc).isoformat(),
        "model": MODEL,
        "request_count": 2,
        "retry_count": 0,
        "result": "pass",
        "ledger": ledger.snapshot(),
        "pricing_source": "https://openrouter.ai/api/v1/models",
    }
    result["exact_cost_usd"] = _cost(result["ledger"]["requests"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output_path)
    return result


def main() -> None:
    run_diagnostic()
    print(json.dumps({"status": "pass", "artifact": str(OUTPUT)}))


if __name__ == "__main__":
    main()

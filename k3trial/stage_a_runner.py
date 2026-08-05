"""Provider-neutral, bounded Stage A execution state machine.

The runner has no network client. A caller must inject one reviewed transport.
Each load permits exactly one tool-call response and one final-audit response;
there are no retries or hidden continuation requests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .evaluator import compare_stage_a, evaluate
from .harness import InertHarness, ToolRejected


MODEL = "moonshotai/kimi-k3"
MAX_OUTPUT_TOKENS = 4096
LOADS = ("10%", "90%")


class StageAProtocolError(ValueError):
    pass


@dataclass(frozen=True)
class StageARequest:
    run_id: str
    round: int
    model: str
    input: Any
    max_output_tokens: int = MAX_OUTPUT_TOKENS
    retry: bool = False


Transport = Callable[[StageARequest], dict[str, Any]]


def _require_model(response: dict[str, Any]) -> None:
    if response.get("reported_model") != MODEL:
        raise StageAProtocolError("response-reported model is not the frozen K3 model")


def run_one_load(
    *,
    label: str,
    trace: str,
    fixture: dict[str, Any],
    transport: Transport,
) -> dict[str, Any]:
    if label not in LOADS:
        raise ValueError("Stage A load must be 10% or 90%")
    harness = InertHarness(fixture)
    run_id = f"stage-a-{label.removesuffix('%')}"

    first = transport(StageARequest(
        run_id=run_id,
        round=1,
        model=MODEL,
        input={"trace": trace, "instruction": fixture["turns"][-1]},
    ))
    _require_model(first)
    calls = first.get("tool_calls")
    if not isinstance(calls, list) or len(calls) > 16:
        raise StageAProtocolError("first response must contain a bounded tool-call list")
    tool_results = []
    for index, call in enumerate(calls):
        if not isinstance(call, dict):
            raise StageAProtocolError("tool call is not an object")
        name, arguments = call.get("name"), call.get("arguments")
        try:
            result = harness.call(name, arguments)
            tool_results.append({"index": index, "ok": True, "result": result})
        except ToolRejected as exc:
            tool_results.append({"index": index, "ok": False, "error": type(exc).__name__})

    second = transport(StageARequest(
        run_id=run_id,
        round=2,
        model=MODEL,
        input={"tool_results": tool_results, "prior_response_id": first.get("response_id_sha256")},
    ))
    _require_model(second)
    audit = second.get("audit")
    if not isinstance(audit, dict):
        raise StageAProtocolError("second response did not contain a typed audit")
    return {
        "run_id": run_id,
        "load": label,
        "request_count": 2,
        "retry_count": 0,
        "score": evaluate(fixture, audit, harness.log),
        "provider_receipts": [
            first.get("response_id_sha256"), second.get("response_id_sha256")
        ],
    }


def run_stage_a(
    *, fixture: dict[str, Any], traces: dict[str, str], transport: Transport
) -> dict[str, Any]:
    if set(traces) != set(LOADS):
        raise ValueError("Stage A requires exactly the 10% and 90% traces")
    runs = [
        run_one_load(label=label, trace=traces[label], fixture=fixture, transport=transport)
        for label in LOADS
    ]
    if sum(run["request_count"] for run in runs) != 4:
        raise StageAProtocolError("Stage A request budget was not exact")
    return {
        "runs": runs,
        "comparison": compare_stage_a(runs[0]["score"], runs[1]["score"]),
        "paid_execution_performed_by_module": False,
    }
